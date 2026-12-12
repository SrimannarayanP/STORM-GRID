# train.py


from pathlib import Path
from torch.utils.data import DataLoader

import torch.nn as nn
import torch.optim as optim

import argparse, logging, sys, torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import (
    CHECKPOINTS_DIR,
    GRAVITY,
    IN_CHANNELS,
    MAX_PRESSURE_DEFICIT,
    MAX_SURGE,
    MAX_TOPO,
    MAX_VEL,
    MAX_WIND,
    OMEGA_EARTH,
    RHO_AIR,
    RHO_WATER,
    TRAINING_TENSORS_DIR
)
from ingestion.global_catalog import stratified_train_val_split
from models.surge_dataset import HydroDataset, build_forcing_seq
from models.surge_unet import RecurrentSurgeUNet, load_checkpoint_flexible, resolve_best_checkpoint


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


def spherical_gradient_xy(field: torch.Tensor, dx_row_m: torch.Tensor, dy_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
        Computes batched 2nd-order central spatial derivatives (df/dx, df/dy) where each sample in the batch carries its own lat-dependent zonal spacing dx_row_m
        (B, 1, H, 1) & meridional spacing dy_m (B, 1, 1, 1).
    """

    # Zonal derivative along X (dim = 3)
    gx_int = (field[:, :, :, 2:] - field[:, :, :, :-2])/(2.0*dx_row_m)
    gx_left = (field[:, :, :, 1:2] - field[:, :, :, 0:1])/dx_row_m
    gx_right = (field[:, :, :, -1:] - field[:, :, :, -2:-1])/dx_row_m
    df_dx = torch.cat([gx_left, gx_int, gx_right], dim = 3)

    # Meridional derivative along Y (dim = 2)
    gy_int = (field[:, :, 2:, :] - field[:, :, :-2, :])/(2.0*dy_m)
    gy_bot = (field[:, :, 1:2, :] - field[:, :, 0:1, :])/dy_m
    gy_top = (field[:, :, -1:, :] - field[:, :, -2:-1, :])/dy_m
    df_dy = torch.cat([gy_bot, gy_int, gy_top], dim = 2)

    return df_dx, df_dy


class AutoregressivePINNLoss(nn.Module):

    """
        Enforces the Spherical 2D Depth-Integrated Shallow-H2O Eqs across arbitrary lats & both hemispheres:
        - Dynamic per-pixel Coriolis param f(lat) = 2*Omega*sin(lat) (>0 in NH, <0 in SH, 0 at Equator)
        - Spherical meridian convergence cos(lat) in mass conservation & zonal derivatives dx(lat)
        - Inverted-barometer atm-ic pressure gradient forcing (-1/rho_w * grad(P_atm))
        - Hurricane-capped Large & Pond (1981) / Powell (2003) wind drag coeff Cd(|W|)
    """

    def __init__(self, dt: float = 300.0, dry_tolerance: float = 0.05):
        super().__init__()

        self.dt = dt
        self.dry_tolerance = dry_tolerance
        self.gravity = GRAVITY
        self.manning_n = 0.02
        self.rho_air = RHO_AIR
        self.rho_water = RHO_WATER
        self.omega = OMEGA_EARTH

    def compute_pde_loss(
        self,
        pred_scaled: torch.Tensor,
        prev_scaled: torch.Tensor,
        forces_scaled: torch.Tensor,
        dx_row_m: torch.Tensor,
        dy_m: torch.Tensor
    ) -> torch.Tensor:
        # Enforce float32 precision for finite-difference PDE op-ers even when model runs under bfloat16 autocast
        pred_f = pred_scaled.float()
        prev_f = prev_scaled.float()
        forces_f = forces_scaled.float()
        dx_row = dx_row_m.float()
        dy_val = dy_m.float()

        zeta_pred = pred_f[:, 0:1]*MAX_SURGE
        u_pred = pred_f[:, 1:2]*MAX_VEL
        v_pred = pred_f[:, 2:3]*MAX_VEL

        zeta_prev = prev_f[:, 0:1]*MAX_SURGE
        u_prev = prev_f[:, 1:2]*MAX_VEL
        v_prev = prev_f[:, 2:3]*MAX_VEL

        topo = forces_f[:, 0:1]*MAX_TOPO
        wind_u = forces_f[:, 1:2]*MAX_WIND
        wind_v = forces_f[:, 2:3]*MAX_WIND
        p_deficit = forces_f[:, 3:4]*MAX_PRESSURE_DEFICIT
        sin_lat = forces_f[:, 4:5]
        cos_lat = torch.clamp(forces_f[:, 5:6], min = 0.05)

        coriolis_f = 2.0*self.omega*sin_lat

        H_prev = zeta_prev - topo
        wet_mask = (H_prev > self.dry_tolerance).float().detach()
        H_pred = torch.clamp(zeta_pred - topo, min = 1.0)

        # 1. Spherical Mass Conservation: dzeta/dt + d(Hu)/dx + (1/cos(lat))*d(Hv*cos(lat))/dy = 0
        hu = H_pred*u_pred
        hv_cos = H_pred*v_pred*cos_lat

        dzeta_dt = (zeta_pred - zeta_prev)/self.dt
        d_hu_dx, _ = spherical_gradient_xy(hu, dx_row, dy_val)
        _, d_hvcos_dy = spherical_gradient_xy(hv_cos, dx_row, dy_val)
        d_hv_dy_sph = d_hvcos_dy/cos_lat

        mass_residual = (dzeta_dt + d_hu_dx + d_hv_dy_sph)/torch.clamp(H_pred, min = 5.0)

        # 2. Spherical Momentum Conservation with Coriolis f(lat), Atm-ic Pressure Deficit, & Hurricane Drag
        du_dx, du_dy = spherical_gradient_xy(u_pred, dx_row, dy_val)
        dv_dx, dv_dy = spherical_gradient_xy(v_pred, dx_row, dy_val)
        dzeta_dx, dzeta_dy = spherical_gradient_xy(zeta_pred, dx_row, dy_val)
        dpdef_dx, dpdef_dy = spherical_gradient_xy(p_deficit, dx_row, dy_val)

        vel_mag = torch.sqrt(u_pred**2 + v_pred**2 + 1e-6)
        wind_mag = torch.sqrt(wind_u**2 + wind_v**2 + 1e-6)

        cd = torch.clamp(0.00049 + 0.000065*wind_mag, min = 0.0012, max = 0.0025)
        H_4_3 = (H_pred**(4.0/3.0)) + 1e-4
        denom_wind = (self.rho_water*H_pred) + 1.0

        bottom_friction_x = (self.gravity*(self.manning_n**2)*u_pred*vel_mag)/H_4_3
        bottom_friction_y = (self.gravity*(self.manning_n**2)*v_pred*vel_mag)/H_4_3

        wind_stress_x = (self.rho_air*cd*wind_u*wind_mag)/denom_wind
        wind_stress_y = (self.rho_air*cd*wind_v*wind_mag)/denom_wind

        # Inverted barometer acceleration: -1/rho_w*d(msl)/dx = +1/rho_w*d(p_deficit)/dx
        p_grad_accel_x = dpdef_dx/self.rho_water
        p_grad_accel_y = dpdef_dy/self.rho_water

        du_dt = (u_pred - u_prev)/self.dt
        dv_dt = (v_pred - v_prev)/self.dt

        mom_x_residual = (du_dt + (u_pred*du_dx) + (v_pred*du_dy) + (self.gravity*dzeta_dx) - p_grad_accel_x - (coriolis_f*v_pred) - wind_stress_x + bottom_friction_x)/self.gravity

        mom_y_residual = (dv_dt + (u_pred*dv_dx) + (v_pred*dv_dy) + (self.gravity*dzeta_dy) - p_grad_accel_y + (coriolis_f*u_pred) - wind_stress_y + bottom_friction_y )/self.gravity

        diff_x = (pred_f[:, :, :, 1:] - pred_f[:, :, :, :-1])*(wet_mask[:, :, :, 1:]*wet_mask[:, :, :, :-1])
        diff_y = (pred_f[:, :, 1:, :] - pred_f[:, :, :-1, :])*(wet_mask[:, :, 1:, :]*wet_mask[:, :, :-1, :])
        smoothness_loss = torch.mean(diff_x**2) + torch.mean(diff_y**2)

        masked_mass = mass_residual*wet_mask
        masked_mom_x = mom_x_residual*wet_mask
        masked_mom_y = mom_y_residual*wet_mask

        return torch.mean(masked_mass**2) + torch.mean(masked_mom_x**2) + torch.mean(masked_mom_y**2) + 0.01*smoothness_loss

    def compute_data_loss(self, final_pred_scaled: torch.Tensor, target_scaled: torch.Tensor, static_bathy_m: torch.Tensor) -> torch.Tensor:
        pred_f = final_pred_scaled.float()
        tgt_f = target_scaled.float()
        bathy_f = static_bathy_m.float()

        wet_mask = (bathy_f < 0.0).float()
        ocean_depth = torch.clamp(-bathy_f, min = 1.0)
        # Up-weight shallow continental shelves & estuaries (<40m depth) up to 4x across all global coastlines
        coastal_weight = wet_mask*(1.0 + 3.0*torch.exp(-ocean_depth/40.0))
        weight_norm = torch.clamp(torch.mean(coastal_weight), min = 1e-4)
        wet_norm = torch.clamp(torch.mean(wet_mask), min = 1e-4)

        loss_h = torch.mean(((pred_f[:, 0:1] - tgt_f[:, 0:1])**2)*coastal_weight)/weight_norm
        vel_loss = torch.mean(((pred_f[:, 1:3] - tgt_f[:, 1:3])**2)*wet_mask)/wet_norm

        return loss_h + 0.15*vel_loss


@torch.no_grad()
def eval_val_rollout(model, val_loader, criterion, fluid_scale_tensor, sub_steps_per_hour, device, max_batches = None):
    """Evals 12-hr autoregressive rollout MSE across held-out multi-basin validation windows."""

    model.eval()
    total_val_loss = 0.0
    evaluated_batches = 0

    for b_idx, (static_geo, meteo_seq, fluid_seq, t_hrs_seq, _, _) in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break

        static_geo = static_geo.to(device, non_blocking = True)
        meteo_seq = meteo_seq.to(device, non_blocking = True)
        fluid_seq = fluid_seq.to(device, non_blocking = True)
        t_hrs_seq = t_hrs_seq.to(device, non_blocking = True)

        curr_fluid_scaled = fluid_seq[:, 0]/fluid_scale_tensor
        hidden_state = None

        for step_h in range(meteo_seq.size(1) - 1):
            forcing_seq = build_forcing_seq(static_geo, meteo_seq[:, step_h], meteo_seq[:, step_h + 1], t_hrs_seq[:, step_h], sub_steps_per_hour)
            pred_seq, hidden_state = model(forcing_seq, curr_fluid_scaled, hidden_state = hidden_state, return_hidden = True)
            curr_fluid_scaled = pred_seq[:, -1]

        target_scaled = fluid_seq[:, -1]/fluid_scale_tensor
        total_val_loss += criterion.compute_data_loss(curr_fluid_scaled, target_scaled, static_geo[:, 0:1]).item()
        evaluated_batches += 1

    return total_val_loss/max(evaluated_batches, 1)


def train_checkpointed_surrogate(epochs: int = 15, batch_size: int = 2, warm_start: bool = True, smoke_test: bool = False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_bf16 = (device.type == 'cuda') and torch.cuda.is_bf16_supported()

    logging.info(f"Compute engine: {device} | AMP bfloat16: {use_bf16}")

    sub_steps_per_hour = 12
    dt_seconds = 3600.0/sub_steps_per_hour
    pde_weight = 1e-2
    max_rollout_hrs = 12

    all_storm_files = sorted(TRAINING_TENSORS_DIR.glob('structured_surge_*.nc'))
    if not all_storm_files:
        logging.critical(f"No structured storm tensors found in {TRAINING_TENSORS_DIR}.")

        return

    train_files, val_files = stratified_train_val_split(all_storm_files, val_fraction = 0.2)
    if val_files:
        logging.info(f"Stratified global split: {len(train_files)} train storm(s) | {len(val_files)} held-out val storm(s): {[p.name for p in val_files]}")
    else:
        logging.info(f"Single-storm training mode on: {train_files[0].name}")

    dataset = HydroDataset(TRAINING_TENSORS_DIR, rollout_hrs = max_rollout_hrs, tensor_paths = train_files)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True, pin_memory = (device.type == 'cuda'))
    val_loader = (
        DataLoader(HydroDataset(TRAINING_TENSORS_DIR, rollout_hrs = max_rollout_hrs, tensor_paths = val_files), batch_size = batch_size, shuffle = False)
        if val_files else None
    )

    model = RecurrentSurgeUNet(in_channels = IN_CHANNELS, out_channels = 3).to(device)

    if warm_start:
        try:
            ckpt = resolve_best_checkpoint(CHECKPOINTS_DIR)
            mode_desc = load_checkpoint_flexible(model, ckpt, device)
            logging.info(f"Warm-started global model from checkpoint: {mode_desc}")
        except FileNotFoundError:
            logging.info("Training global 19-channel model from scratch (no prior checkpoint found).")

    optimizer = optim.AdamW(model.parameters(), lr = 2e-4, weight_decay = 1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = max(epochs, 1), eta_min = 2e-5)
    criterion = AutoregressivePINNLoss(dt = dt_seconds, dry_tolerance = 0.05).to(device)

    fluid_scale_tensor = torch.tensor([MAX_SURGE, MAX_VEL, MAX_VEL], device = device).view(1, 3, 1, 1)
    best_metric = float('inf')
    max_batches = 3 if smoke_test else None

    for epoch in range(epochs):
        model.train()
        running_total_loss = running_data_loss = 0.0
        steps_ran = 0
        max_k_this_epoch = min(max_rollout_hrs - 1, epoch*2)

        for batch_idx, (static_geo, meteo_seq, fluid_seq, t_hrs_seq, dx_row_m, dy_m) in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            static_geo = static_geo.to(device, non_blocking = True)
            meteo_seq = meteo_seq.to(device, non_blocking = True)
            fluid_seq = fluid_seq.to(device, non_blocking = True)
            t_hrs_seq = t_hrs_seq.to(device, non_blocking = True)
            dx_row_m = dx_row_m.to(device, non_blocking = True)
            dy_m = dy_m.to(device, non_blocking = True)

            optimizer.zero_grad()

            unroll_k = (batch_idx%(max_k_this_epoch + 1)) if max_k_this_epoch > 0 else 0
            curr_fluid_scaled = fluid_seq[:, 0]/fluid_scale_tensor
            hidden_state = None

            if unroll_k > 0:
                with torch.no_grad():
                    for step_h in range(unroll_k):
                        f_seq = build_forcing_seq(static_geo, meteo_seq[:, step_h], meteo_seq[:, step_h + 1], t_hrs_seq[:, step_h], sub_steps_per_hour)
                        with torch.amp.autocast('cuda', dtype = torch.bfloat16, enabled = use_bf16):
                            pred_seq, hidden_state = model(f_seq, curr_fluid_scaled, hidden_state = hidden_state, return_hidden = True)
                        curr_fluid_scaled = pred_seq[:, -1].float()

                curr_fluid_scaled = curr_fluid_scaled.detach()
                hidden_state = (hidden_state[0].detach(), hidden_state[1].detach())

            forcing_seq = build_forcing_seq(static_geo, meteo_seq[:, unroll_k], meteo_seq[:, unroll_k + 1], t_hrs_seq[:, unroll_k], sub_steps_per_hour)

            with torch.amp.autocast('cuda', dtype = torch.bfloat16, enabled = use_bf16):
                pred_fluid_seq_scaled = model(forcing_seq, curr_fluid_scaled, hidden_state = hidden_state)

            pred_fluid_seq_f32 = pred_fluid_seq_scaled.float()
            total_pde_loss = 0.0
            step_prev_scaled = curr_fluid_scaled.float()

            for t in range(sub_steps_per_hour):
                next_fluid_scaled = pred_fluid_seq_f32[:, t]
                curr_forces_scaled = forcing_seq[:, t]
                total_pde_loss += criterion.compute_pde_loss(next_fluid_scaled, step_prev_scaled, curr_forces_scaled, dx_row_m, dy_m)
                step_prev_scaled = next_fluid_scaled

            mean_pde_loss = total_pde_loss/sub_steps_per_hour
            final_fluid_state_scaled = pred_fluid_seq_f32[:, -1]
            target_scaled = fluid_seq[:, unroll_k + 1]/fluid_scale_tensor

            data_loss = criterion.compute_data_loss(final_fluid_state_scaled, target_scaled, static_geo[:, 0:1])
            total_loss = data_loss + (pde_weight*mean_pde_loss)
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = 1.0)
            optimizer.step()

            running_total_loss += total_loss.item()
            running_data_loss += data_loss.item()
            steps_ran += 1

            if (batch_idx + 1)%10 == 0 or (batch_idx + 1) == len(dataloader) or (max_batches and batch_idx + 1 == max_batches):
                logging.info(
                    f"Ep [{epoch + 1}/{epochs}] Batch [{batch_idx + 1}/{max_batches or len(dataloader)}] (k = {unroll_k}h) | "
                    f"Total Loss: {total_loss.item():.6f} | Data MSE: {data_loss.item():.6f} | PDE Mean: {mean_pde_loss.item():.6f}"
                )

        scheduler.step()

        epoch_loss = running_total_loss/max(steps_ran, 1)
        epoch_data_mse = running_data_loss/max(steps_ran, 1)

        if val_loader is not None:
            val_loss = eval_val_rollout(model, val_loader, criterion, fluid_scale_tensor, sub_steps_per_hour, device, max_batches = max_batches)
            logging.info(f"*** Epoch {epoch + 1}/{epochs} Complete | Avg Train Loss: {epoch_loss:.6f} | Val 12h Rollout Loss: {val_loss:.6f} ***")
            tracked_metric = val_loss
        else:
            logging.info(f"*** Epoch {epoch + 1}/{epochs} Complete | Avg Total Loss: {epoch_loss:.6f} | Avg Data MSE: {epoch_data_mse:.6f} ***")
            tracked_metric = epoch_loss if (smoke_test or max_k_this_epoch == (max_rollout_hrs - 1)) else float('inf')

        if smoke_test:
            torch.save(model.state_dict(), CHECKPOINTS_DIR/'global_surge_unet_smoke.pt')
            logging.info("Smoke-test epoch complete -> saved global_surge_unet_smoke.pt (leaving production best checkpoint untouched).")
            continue

        torch.save(model.state_dict(), CHECKPOINTS_DIR/f'global_surge_unet_weights_epoch_{epoch + 1}.pt')

        if tracked_metric < best_metric:
            best_metric = tracked_metric
            torch.save(model.state_dict(), CHECKPOINTS_DIR/'global_surge_unet_best.pt')
            logging.info(f"Saved new best global checkpoint -> global_surge_unet_best.pt (metric = {best_metric:.6f})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "Trains the 19-channel Global Relocatable Cyclone Surge PINN.")
    parser.add_argument('--epochs', type = int, default = 15, help = "Number of training epochs.")
    parser.add_argument('--batch-size', type = int, default = 2, help = "Mini-batch size (2 fits comfortably in 6GB VRAM).")
    parser.add_argument('--no-warm-start', action = 'store_true', help = "Disable warm-starting from existing checkpoints.")
    parser.add_argument('--smoke-test', action = 'store_true', help = "Run 3 batches per epoch to verify training pipeline rapidly.")
    args = parser.parse_args()

    train_checkpointed_surrogate(
        epochs = args.epochs,
        batch_size = args.batch_size,
        warm_start = (not args.no_warm_start),
        smoke_test = args.smoke_test,
    )