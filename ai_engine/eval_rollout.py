# eval_rollout.py


from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import argparse, logging, sys, torch


sys.path.insert(0, str(Path(__file__).resolve().parents[0]))


from config import CHECKPOINTS_DIR, IN_CHANNELS, MAX_SURGE, MAX_VEL, PROCESSED_DIR, STD_ATM_PA, TRAINING_TENSORS_DIR, DomainPatch
from ingestion.global_catalog import infer_file_basin_and_hemisphere, stratified_train_val_split
from models.surge_dataset import J2000_EPOCH, build_forcing_seq, build_static_geo_np
from models.surge_unet import RecurrentSurgeUNet, load_checkpoint_flexible, resolve_best_checkpoint


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


def eval_single_storm_rollout(
    test_file: Path,
    model: RecurrentSurgeUNet,
    device: torch.device,
    rollout_hrs: int = 24,
    sub_steps_per_hr: int = 12,
    start_t: int = 0,
    save_plot: bool = True,
) -> dict:
    with xr.open_dataset(test_file, engine = 'h5netcdf') as ds:
        patch = DomainPatch.from_dataset(ds)
        topo = np.nan_to_num(ds['topo'].values, nan = 0.0).astype(np.float32)
        surge_h = np.nan_to_num(ds['surge_h'].values, nan = 0.0).astype(np.float32)
        surge_u = np.nan_to_num(ds['surge_u'].values, nan = 0.0).astype(np.float32)
        surge_v = np.nan_to_num(ds['surge_v'].values, nan = 0.0).astype(np.float32)
        wind_u = np.nan_to_num(ds['wind_u'].values, nan = 0.0).astype(np.float32)
        wind_v = np.nan_to_num(ds['wind_v'].values, nan = 0.0).astype(np.float32)

        if 'msl' in ds.data_vars:
            msl = np.nan_to_num(ds['msl'].values, nan = STD_ATM_PA).astype(np.float32)
            p_def = (STD_ATM_PA - msl).astype(np.float32)
        else:
            p_def = np.zeros_like(wind_u, dtype = np.float32)

        t_hrs = ((ds['time'].values - J2000_EPOCH)/np.timedelta64(1, 'h')).astype(np.float64)

    rollout_hrs = min(rollout_hrs, len(t_hrs) - start_t - 1)
    ocean_mask = topo < 0.0

    static_geo_t = torch.from_numpy(build_static_geo_np(topo, patch)).unsqueeze(0).to(device)
    curr_fluid = torch.from_numpy(np.stack([surge_h[start_t], surge_u[start_t], surge_v[start_t]], axis = 0)).unsqueeze(0).float().to(device)

    scale_fluid = torch.tensor([MAX_SURGE, MAX_VEL, MAX_VEL], device = device).view(1, 3, 1, 1)
    curr_fluid_scaled = curr_fluid/scale_fluid

    snapshots = {}
    horizons_to_plot = [h for h in (1, 6, 12, 24) if h <= rollout_hrs] or [rollout_hrs]
    hidden_state = None
    final_rmse_cm = final_mae_cm = 0.0

    with torch.no_grad():
        for h in range(1, rollout_hrs + 1):
            t0 = start_t + h - 1
            t1 = start_t + h

            m_t0 = torch.from_numpy(np.stack([wind_u[t0], wind_v[t0], p_def[t0]], axis = 0)).unsqueeze(0).float().to(device)
            m_t1 = torch.from_numpy(np.stack([wind_u[t1], wind_v[t1], p_def[t1]], axis = 0)).unsqueeze(0).float().to(device)

            forcing_seq = build_forcing_seq(static_geo_t, m_t0, m_t1, float(t_hrs[t0]), sub_steps_per_hr)
            pred_seq_scaled, hidden_state = model(forcing_seq, curr_fluid_scaled, hidden_state = hidden_state, return_hidden = True)
            curr_fluid_scaled = pred_seq_scaled[:, -1]

            pred_h_m = (curr_fluid_scaled[0, 0].cpu().numpy())*MAX_SURGE
            true_h_m = surge_h[t1]

            diff_cm = (pred_h_m - true_h_m)[ocean_mask]*100.0
            rmse_cm = float(np.sqrt(np.mean(diff_cm**2)))
            mae_cm = float(np.mean(np.abs(diff_cm)))
            final_rmse_cm, final_mae_cm = rmse_cm, mae_cm

            if h in horizons_to_plot or h%6 == 0:
                logging.info(f"[{test_file.name} | {patch.patch_id} ({patch.hemisphere})] +{h:02d}h | Ocean RMSE: {rmse_cm:6.2f}cm | MAE: {mae_cm:6.2f}cm")

            if h in horizons_to_plot:
                snapshots[h] = (true_h_m, pred_h_m, np.abs(pred_h_m - true_h_m)*100.0, rmse_cm)

    if save_plot and snapshots:
        fig, axes = plt.subplots(len(horizons_to_plot), 3, figsize = (15, 4*len(horizons_to_plot)), constrained_layout = True)
        if len(horizons_to_plot) == 1:
            axes = axes[None, :]

        extent = [patch.lon_min, patch.lon_max, patch.lat_min, patch.lat_max]

        for row_idx, h in enumerate(horizons_to_plot):
            true_grid, pred_grid, err_grid_cm, rmse_cm = snapshots[h]

            true_masked = np.ma.masked_where(~ocean_mask, true_grid)
            pred_masked = np.ma.masked_where(~ocean_mask, pred_grid)
            err_masked = np.ma.masked_where(~ocean_mask, err_grid_cm)

            vmin = min(float(np.min(true_masked)), float(np.min(pred_masked)))
            vmax = max(float(np.max(true_masked)), float(np.max(pred_masked)))

            im0 = axes[row_idx, 0].imshow(true_masked, origin = 'lower', extent = extent, cmap = 'viridis', vmin = vmin, vmax = vmax)
            axes[row_idx, 0].set_title(f"+{h}h Ground Truth ADCIRC (m) [{patch.patch_id}]")
            plt.colorbar(im0, ax = axes[row_idx, 0], fraction = 0.046)

            im1 = axes[row_idx, 1].imshow(pred_masked, origin = 'lower', extent = extent, cmap = 'viridis', vmin = vmin, vmax = vmax)
            axes[row_idx, 1].set_title(f"+{h}h Global PINN Rollout (m)")
            plt.colorbar(im1, ax = axes[row_idx, 1], fraction = 0.046)

            im2 = axes[row_idx, 2].imshow(err_masked, origin = 'lower', extent = extent, cmap = 'magma', vmin = 0.0)
            axes[row_idx, 2].set_title(f"+{h}h Abs Err (cm) | RMSE: {rmse_cm:.2f}cm")
            plt.colorbar(im2, ax = axes[row_idx, 2], fraction = 0.046)

        out_plot = PROCESSED_DIR/'rollout_24h_eval.png'
        plt.savefig(out_plot, dpi = 200)
        plt.close(fig)
        logging.info(f"Saved {rollout_hrs}-hr global rollout diagnostic plot to: {out_plot}")

    basin, hemi = infer_file_basin_and_hemisphere(test_file)

    return {'file': test_file.name, 'basin': basin, 'hemisphere': hemi, 'rmse_cm': final_rmse_cm, 'mae_cm': final_mae_cm}


def eval_24h_rollout(rollout_hrs: int = 24, sub_steps_per_hr: int = 12, start_t: int = 0, target_file: str | None = None, eval_all_val: bool = False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    latest_chkpt = resolve_best_checkpoint(CHECKPOINTS_DIR)

    tensor_files = sorted(TRAINING_TENSORS_DIR.glob('structured_surge_*.nc'))
    if not tensor_files:
        raise FileNotFoundError(f"No structured tensors found in {TRAINING_TENSORS_DIR}.")

    model = RecurrentSurgeUNet(in_channels = IN_CHANNELS, out_channels = 3).to(device)
    ckpt_desc = load_checkpoint_flexible(model, latest_chkpt, device)
    model.eval()

    if target_file:
        cand = Path(target_file)
        if not cand.exists():
            matches = [p for p in tensor_files if target_file in p.name]
            if not matches:
                raise FileNotFoundError(f"No structured tensor matching '{target_file}' in {TRAINING_TENSORS_DIR}.")
            cand = matches[0]
        files_to_eval = [cand]
    elif eval_all_val and len(tensor_files) >= 2:
        _, val_files = stratified_train_val_split(tensor_files, val_fraction = 0.2)
        files_to_eval = val_files
    else:
        _, val_files = stratified_train_val_split(tensor_files, val_fraction = 0.2)
        files_to_eval = [val_files[-1]] if val_files else [tensor_files[-1]]

    logging.info(f"Loaded weights: {ckpt_desc} | Evaluating {len(files_to_eval)} storm file(s)...")

    results = []
    for idx, f_path in enumerate(files_to_eval):
        res = eval_single_storm_rollout(
            test_file = f_path,
            model = model,
            device = device,
            rollout_hrs = rollout_hrs,
            sub_steps_per_hr = sub_steps_per_hr,
            start_t = start_t,
            save_plot = (idx == len(files_to_eval) - 1),
        )
        results.append(res)

    if len(results) > 1:
        mean_rmse = float(np.mean([r['rmse_cm'] for r in results]))
        mean_mae = float(np.mean([r['mae_cm'] for r in results]))
        logging.info(f"=== Multi-Basin Validation Summary ({len(results)} storms) | Mean +{rollout_hrs}h RMSE: {mean_rmse:.2f}cm | Mean MAE: {mean_mae:.2f}cm ===")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "Evaluates autoregressive PINN surge rollouts on held-out global storms.")
    parser.add_argument('--hours', type = int, default = 24, help = "Rollout horizon in hours.")
    parser.add_argument('--start-t', type = int, default = 0, help = "Starting hour index within storm cube.")
    parser.add_argument('--file', type = str, default = None, help = "Specific structured_surge_*.nc file or event substring.")
    parser.add_argument('--all-val', action = 'store_true', help = "Evaluate across all stratified held-out validation storms.")
    args = parser.parse_args()

    eval_24h_rollout(rollout_hrs = args.hours, start_t = args.start_t, target_file = args.file, eval_all_val = args.all_val)
