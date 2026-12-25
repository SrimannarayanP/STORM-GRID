# surge_unet.py


from pathlib import Path
from torch.utils.checkpoint import checkpoint

import torch.nn as nn

import logging, sys, time, torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import (FORCING_CHANNELS, IN_CHANNELS, DT_SECONDS, SUBSTEPS_PER_HOUR,
                    MAX_TOPO, MAX_WIND, MAX_PRESSURE_DEFICIT, MAX_SURGE, MAX_VEL)
from models.harmonics import MIN_HISTORY_HOURS, PERIODS


def model_spec(mode):
    return dict(version=1, mode=mode, dt_seconds=DT_SECONDS, substeps=SUBSTEPS_PER_HOUR,
                scales=[MAX_TOPO, MAX_WIND, MAX_PRESSURE_DEFICIT, MAX_SURGE, MAX_VEL],
                periods=PERIODS, min_history_hours=MIN_HISTORY_HOURS if mode == 'residual' else 0)


def checkpoint_payload(model):
    return dict(spec=model_spec(model.mode), state_dict=model.state_dict())


def checkpoint_state(payload, mode):
    if isinstance(payload, dict) and 'spec' in payload:
        if payload['spec'] != model_spec(mode) or set(payload) != {'spec', 'state_dict'}:
            raise ValueError('Incompatible checkpoint mode, timestep or normalization')
        return payload['state_dict']
    if mode != 'direct':
        raise ValueError('Residual mode requires an explicitly compatible checkpoint')
    return payload


class DoubleConv(nn.Module):

    """Dual convolutional block using GroupNorm (immune to recurrent checkpointing & batch-size skew) + replicate boundary padding."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1, padding_mode = 'replicate', bias = False),
            nn.GroupNorm(num_groups = 8, num_channels = out_channels),
            nn.ReLU(inplace = True),
            nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1, padding_mode = 'replicate', bias = False),
            nn.GroupNorm(num_groups = 8, num_channels = out_channels),
            nn.ReLU(inplace = True)
        )

    def forward(self, x):

        return self.conv(x)


class UpSampleBlock(nn.Module):

    """Bilinear upsampling + 3x3 convolution to eliminate ConvTranspose2d checkerboard artifacts."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.Sequential(
            nn.Upsample(scale_factor = 2, mode = 'bilinear', align_corners = False),
            nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1, padding_mode = 'replicate', bias = False),
            nn.GroupNorm(num_groups = 8, num_channels = out_channels),
            nn.ReLU(inplace = True)
        )

    def forward(self, x):

        return self.up(x)


class ConvLSTMCell(nn.Module):

    """2D Convolutional LSTM Cell. Replaces matrix multiplications with convolutions to preserve spatial gradients."""

    def __init__(self, input_dim, hidden_dim, kernel_size):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        padding = kernel_size//2

        self.conv = nn.Conv2d(in_channels = input_dim + hidden_dim, out_channels = 4*hidden_dim, kernel_size = kernel_size, padding = padding, bias = True)

    def forward(self, input_tensor, curr_state):
        h_curr, c_curr = curr_state

        combined = torch.cat([input_tensor, h_curr], dim = 1)
        combined_conv = self.conv(combined)

        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim = 1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f*c_curr + i*g
        h_next = o*torch.tanh(c_next)

        return h_next, c_next

    def init_hidden(self, batch_size, image_size, device):
        height, width = image_size

        return (torch.zeros(batch_size, self.hidden_dim, height, width, device = device), torch.zeros(batch_size, self.hidden_dim, height, width, device = device))


class RecurrentSurgeUNet(nn.Module):

    """
        Global Relocatable Spatiotemporal Physics-Informed CNN + ConvLSTM Surrogate.
        Default 19 input channels = 16 global forcing channels [bathy, wind_u, wind_v, p_deficit, sin_lat, cos_lat, sin_lon, cos_lon, 8x local-phase tides]
                                  + 3 fluid state channels [surge_h, surge_u, surge_v].
    """

    def __init__(self, in_channels: int = IN_CHANNELS, out_channels: int = 3, mode: str = "direct"):
        super().__init__()

        if mode not in ('direct', 'residual'):
            raise ValueError('Unknown prediction mode')
        self.mode = mode
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder (Downsampling: 256 -> 128 -> 64 -> 32)
        self.down1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck
        self.lstm_bottleneck = ConvLSTMCell(input_dim = 256, hidden_dim = 256, kernel_size = 3)

        # Checkerboard-free decoder (Upsampling: 32 -> 64 -> 128 -> 256 with aligned skip connections)
        self.up1 = UpSampleBlock(256, 128)
        self.up_conv1 = DoubleConv(384, 128)
        self.up2 = UpSampleBlock(128, 64)
        self.up_conv2 = DoubleConv(192, 64)
        self.up3 = UpSampleBlock(64, 32)
        self.up_conv3 = DoubleConv(96, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size = 1)

    def single_step_forward(self, curr_forces, curr_fluid, h_curr, c_curr, tide=None):
        """Predicts the micro-step residual delta (d_zeta, du, dv) added to curr_fluid."""

        x_t = torch.cat([curr_forces, curr_fluid], dim = 1)

        d1 = self.down1(x_t)
        p1 = self.pool1(d1)
        d2 = self.down2(p1)
        p2 = self.pool2(d2)
        d3 = self.down3(p2)
        p3 = self.pool3(d3)

        h_next, c_next = self.lstm_bottleneck(p3, (h_curr, c_curr))

        u1 = self.up1(h_next)
        u1 = torch.cat([u1, d3], dim = 1)
        u1 = self.up_conv1(u1)
        u2 = self.up2(u1)
        u2 = torch.cat([u2, d2], dim = 1)
        u2 = self.up_conv2(u2)
        u3 = self.up3(u2)
        u3 = torch.cat([u3, d1], dim = 1)
        u3_out = self.up_conv3(u3)

        wet_ocean_mask = (curr_forces[:, 0:1, :, :] < 0.0).float()

        output = torch.tanh(self.final_conv(u3_out))
        delta = 0.012*output*wet_ocean_mask
        next_fluid = torch.clamp(curr_fluid + delta, min = -1.0, max = 1.0)*wet_ocean_mask

        if self.mode == 'residual':
            # An absolute normalized height correction, with the same incremental u/v as direct mode.
            total_h = (tide + output[:, :1].float()) * wet_ocean_mask
            next_fluid = torch.cat((total_h, next_fluid[:, 1:]), dim=1)
        return next_fluid, h_next, c_next

    def forward(self, forcing_sequence, initial_fluid_state, hidden_state = None, return_hidden: bool = False, tide_scaled=None):
        """
            forcing_sequence: (Batch, Seq_Len, 16, H, W)
            initial_fluid_state: (Batch, 3, H, W) -> [h, u, v]
        """

        b, seq_len, _, h, w = forcing_sequence.size()

        if self.mode == 'residual':
            if tide_scaled is None or tide_scaled.shape != (b, seq_len, 1, h, w):
                raise ValueError('Residual mode needs a causal tide for every substep')
        elif tide_scaled is not None:
            raise ValueError('Direct mode does not accept a tide baseline')

        if hidden_state is None:
            h_curr, c_curr = self.lstm_bottleneck.init_hidden(batch_size = b, image_size = (h//8, w//8), device = forcing_sequence.device)
        else:
            h_curr, c_curr = hidden_state

        curr_fluid = initial_fluid_state
        use_chkpt = torch.is_grad_enabled()

        if use_chkpt and not curr_fluid.requires_grad:
            curr_fluid = curr_fluid.detach().requires_grad_(True)

        fluid_outputs = []

        for t in range(seq_len):
            curr_forces = forcing_sequence[:, t, :, :, :]

            tide = tide_scaled[:, t] if tide_scaled is not None else None
            if use_chkpt:
                curr_fluid, h_curr, c_curr = checkpoint(self.single_step_forward, curr_forces, curr_fluid, h_curr, c_curr, tide, use_reentrant = False)
            else:
                curr_fluid, h_curr, c_curr = self.single_step_forward(curr_forces, curr_fluid, h_curr, c_curr, tide)

            fluid_outputs.append(curr_fluid.unsqueeze(1))

        out_seq = torch.cat(fluid_outputs, dim = 1)

        if return_hidden:

            return out_seq, (h_curr, c_curr)

        return out_seq


def load_checkpoint_flexible(model: RecurrentSurgeUNet, ckpt_path: Path, device: torch.device) -> str:
    """
        Loads a 19-channel global checkpoint strictly, or seamlessly adapts a legacy 14-channel checkpoint by mapping:
            legacy [0:3]   (bathy, wu, wv) -> global [0:3]
            global [3:8]   (p_def, sin/cos lat/lon) -> zero-initialized neutral weights
            legacy [3:11]  (8x tidal harmonics) -> global [8:16]
            legacy [11:14] (h, u, v) -> global [16:19]
    """

    state = torch.load(ckpt_path, map_location = device, weights_only = True)
    state = checkpoint_state(state, model.mode)
    if any(not torch.is_tensor(v) or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid checkpoint weights')
    first_key = 'down1.conv.0.weight'

    if model.mode == 'direct' and first_key in state and state[first_key].shape[1] == 14 and model.in_channels == 19:
        old_w = state[first_key]
        new_w = torch.zeros((old_w.shape[0], 19, old_w.shape[2], old_w.shape[3]), dtype = old_w.dtype, device = old_w.device)

        # Rescale first-layer input weights to compensate for expanded MAX_TOPO (4000->8000), MAX_WIND (50->85), MAX_SURGE (10->12)
        new_w[:, 0:1] = old_w[:, 0:1]*(8000.0/4000.0)
        new_w[:, 1:3] = old_w[:, 1:3]*(85.0/50.0)

        # Apply exact SO(2) tidal phase rotation from legacy Odisha reference longitude (86.0E) to global equilibrium phase (omega*t + m*lon)
        ref_lon_rad = 86.0*(3.141592653589793/180.0)
        for k_idx, m_species in enumerate((2, 2, 1, 1)):
            alpha = m_species*ref_lon_rad
            ca, sa = torch.cos(torch.tensor(alpha, dtype = old_w.dtype, device = old_w.device)), torch.sin(torch.tensor(alpha, dtype = old_w.dtype, device = old_w.device))
            ws = old_w[:, 3 + 2*k_idx]
            wc = old_w[:, 4 + 2*k_idx]
            new_w[:, 8 + 2*k_idx] = ws*ca + wc*sa
            new_w[:, 9 + 2*k_idx] = -ws*sa + wc*ca

        new_w[:, 16:17] = old_w[:, 11:12]*(12.0/10.0)
        new_w[:, 17:19] = old_w[:, 12:14]

        if 'final_conv.weight' in state:
            state['final_conv.weight'][0:1] = state['final_conv.weight'][0:1]*(10.0/12.0)
        if 'final_conv.bias' in state and state['final_conv.bias'] is not None:
            state['final_conv.bias'][0:1] = state['final_conv.bias'][0:1]*(10.0/12.0)

        state[first_key] = new_w
        model.load_state_dict(state, strict = True)

        return f"adapted-14ch->19ch ({ckpt_path.name})"

    model.load_state_dict(state, strict = True)

    return f"native-{model.in_channels}ch ({ckpt_path.name})"


def resolve_best_checkpoint(checkpoints_dir: Path) -> Path:
    """Finds the best available global checkpoint, falling back to legacy checkpoints for warm-start/inference."""

    for preferred in ('global_surge_unet_best.pt', 'surge_unet_best.pt'):
        cand = checkpoints_dir/preferred
        if cand.exists():

            return cand

    global_epochs = sorted(checkpoints_dir.glob('global_surge_unet_weights_epoch_*.pt'), key = lambda p: int(p.stem.split('_')[-1]))
    if global_epochs:

        return global_epochs[-1]

    legacy_epochs = sorted(checkpoints_dir.glob('surge_unet_weights_epoch_*.pt'), key = lambda p: int(p.stem.split('_')[-1]))
    if legacy_epochs:

        return legacy_epochs[-1]

    raise FileNotFoundError(f"No trained checkpoints found in {checkpoints_dir}. Run train.py first.")


if __name__ == '__main__':
    logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logging.info(f"Running isolated 12-step 19-channel global architecture & VRAM verification on: {device}")

    model = RecurrentSurgeUNet(in_channels = IN_CHANNELS, out_channels = 3).to(device)

    dummy_forcing = torch.randn(2, 12, FORCING_CHANNELS, 256, 256, device = device)
    dummy_init_fluid = torch.rand(2, 3, 256, 256, device = device) + 0.1

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()

    pred_seq = model(dummy_forcing, dummy_init_fluid)
    loss = pred_seq.mean()
    loss.backward()

    if device.type == 'cuda':
        torch.cuda.synchronize()
        peak_vram_gb = torch.cuda.max_memory_allocated(device)/(1024**3)
    else:
        peak_vram_gb = 0.0

    elapsed = time.perf_counter() - t0
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)

    logging.info(f"Output shape: {list(pred_seq.shape)} (Expected: [2, 12, 3, 256, 256])")
    logging.info(f"12-Step Forward + Backward Time: {elapsed:.2f}s | Peak VRAM: {peak_vram_gb:.2f}GB | Grad NormSum: {grad_norm:.4f}")
