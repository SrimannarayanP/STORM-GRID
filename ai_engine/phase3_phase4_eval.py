"""Phase 3 & Phase 4 multi-arm comparative evaluator for native 19-channel STORM-GRID cyclone models."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import argparse
import csv
import hashlib
import json
import logging
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from benchmark_eval import (
    DRY_TOLERANCE_M,
    _gather_env_git_hardware,
    _load_storm_cube_raw,
    _write_csv,
    audit_checkpoint,
    benchmark_rollout_runtime,
    build_valid_ocean_mask,
    check_split_storm_overlap,
    compute_elevation_metrics_cm,
    compute_relative_rmse_reduction_pct,
    run_initial_state_sensitivity,
    set_reproducible_seed,
    validate_hourly_timestamps,
    verify_and_load_model,
)
from config import (
    CHECKPOINTS_DIR,
    DT_SECONDS,
    IN_CHANNELS,
    MAX_PRESSURE_DEFICIT,
    MAX_SURGE,
    MAX_TOPO,
    MAX_VEL,
    MAX_WIND,
    STD_ATM_PA,
    SUBSTEPS_PER_HOUR,
    DomainPatch,
)
from ingestion.global_catalog import split_by_canonical_storm_id
from models.harmonics import MIN_HISTORY_HOURS
from models.surge_dataset import J2000_EPOCH, build_forcing_seq, build_static_geo_np
from models.surge_unet import RecurrentSurgeUNet
from phase1_phase2_eval import compute_window_peak_metrics, fit_predict_causal_harmonic_tide
from train import EXPERIMENT_CONFIGS, AutoregressivePINNLoss, spherical_gradient_xy


logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")

ARM_ORDER = (
    'A_data_no_rollout',
    'B_pinn_no_rollout',
    'C_data_pushforward',
    'D_pinn_pushforward',
)
ARM_SHORT = {
    'A_data_no_rollout': 'A (Data, k=0)',
    'B_pinn_no_rollout': 'B (PINN, k=0)',
    'C_data_pushforward': 'C (Data, Pushforward)',
    'D_pinn_pushforward': 'D (PINN, Pushforward)',
}
ARM_COLORS = {
    'A_data_no_rollout': '#7f7f7f',
    'B_pinn_no_rollout': '#ff7f0e',
    'C_data_pushforward': '#2ca02c',
    'D_pinn_pushforward': '#1f77b4',
}


def compute_decomposed_pde_residuals(
    criterion: AutoregressivePINNLoss,
    pred_scaled: torch.Tensor,
    prev_scaled: torch.Tensor,
    forces_scaled: torch.Tensor,
    dx_row_m: torch.Tensor,
    dy_m: torch.Tensor,
) -> dict[str, float]:
    """Computes exact Shallow-Water mass, x-momentum, y-momentum, smoothness, and total PDE residual MSEs."""
    pred_f = pred_scaled.float()
    prev_f = prev_scaled.float()
    forces_f = forces_scaled.float()
    dx_row = dx_row_m.float()
    dy_val = dy_m.float()

    zeta_pred = pred_f[:, 0:1] * MAX_SURGE
    u_pred = pred_f[:, 1:2] * MAX_VEL
    v_pred = pred_f[:, 2:3] * MAX_VEL

    zeta_prev = prev_f[:, 0:1] * MAX_SURGE
    u_prev = prev_f[:, 1:2] * MAX_VEL
    v_prev = prev_f[:, 2:3] * MAX_VEL

    topo = forces_f[:, 0:1] * MAX_TOPO
    wind_u = forces_f[:, 1:2] * MAX_WIND
    wind_v = forces_f[:, 2:3] * MAX_WIND
    p_deficit = forces_f[:, 3:4] * MAX_PRESSURE_DEFICIT
    sin_lat = forces_f[:, 4:5]
    cos_lat = torch.clamp(forces_f[:, 5:6], min=0.05)

    coriolis_f = 2.0 * criterion.omega * sin_lat
    H_prev = zeta_prev - topo
    wet_mask = (H_prev > criterion.dry_tolerance).float().detach()
    H_pred = torch.clamp(zeta_pred - topo, min=1.0)

    hu = H_pred * u_pred
    hv_cos = H_pred * v_pred * cos_lat
    dzeta_dt = (zeta_pred - zeta_prev) / criterion.dt
    d_hu_dx, _ = spherical_gradient_xy(hu, dx_row, dy_val)
    _, d_hvcos_dy = spherical_gradient_xy(hv_cos, dx_row, dy_val)
    d_hv_dy_sph = d_hvcos_dy / cos_lat
    mass_residual = (dzeta_dt + d_hu_dx + d_hv_dy_sph) / torch.clamp(H_pred, min=5.0)

    du_dx, du_dy = spherical_gradient_xy(u_pred, dx_row, dy_val)
    dv_dx, dv_dy = spherical_gradient_xy(v_pred, dx_row, dy_val)
    dzeta_dx, dzeta_dy = spherical_gradient_xy(zeta_pred, dx_row, dy_val)
    dpdef_dx, dpdef_dy = spherical_gradient_xy(p_deficit, dx_row, dy_val)

    vel_mag = torch.sqrt(u_pred**2 + v_pred**2 + 1e-6)
    wind_mag = torch.sqrt(wind_u**2 + wind_v**2 + 1e-6)
    cd = torch.clamp(0.00049 + 0.000065 * wind_mag, min=0.0012, max=0.0025)
    H_4_3 = (H_pred**(4.0 / 3.0)) + 1e-4
    denom_wind = (criterion.rho_water * H_pred) + 1.0

    bottom_friction_x = (criterion.gravity * (criterion.manning_n**2) * u_pred * vel_mag) / H_4_3
    bottom_friction_y = (criterion.gravity * (criterion.manning_n**2) * v_pred * vel_mag) / H_4_3
    wind_stress_x = (criterion.rho_air * cd * wind_u * wind_mag) / denom_wind
    wind_stress_y = (criterion.rho_air * cd * wind_v * wind_mag) / denom_wind
    p_grad_accel_x = dpdef_dx / criterion.rho_water
    p_grad_accel_y = dpdef_dy / criterion.rho_water

    du_dt = (u_pred - u_prev) / criterion.dt
    dv_dt = (v_pred - v_prev) / criterion.dt
    mom_x_residual = (du_dt + (u_pred * du_dx) + (v_pred * du_dy) + (criterion.gravity * dzeta_dx) - p_grad_accel_x - (coriolis_f * v_pred) - wind_stress_x + bottom_friction_x) / criterion.gravity
    mom_y_residual = (dv_dt + (u_pred * dv_dx) + (v_pred * dv_dy) + (criterion.gravity * dzeta_dy) - p_grad_accel_y + (coriolis_f * u_pred) - wind_stress_y + bottom_friction_y) / criterion.gravity

    diff_x = (pred_f[:, :, :, 1:] - pred_f[:, :, :, :-1]) * (wet_mask[:, :, :, 1:] * wet_mask[:, :, :, :-1])
    diff_y = (pred_f[:, :, 1:, :] - pred_f[:, :, :-1, :]) * (wet_mask[:, :, 1:, :] * wet_mask[:, :, :-1, :])
    smoothness_mse = float((torch.mean(diff_x**2) + torch.mean(diff_y**2)).item())
    mass_mse = float(torch.mean((mass_residual * wet_mask) ** 2).item())
    mom_x_mse = float(torch.mean((mom_x_residual * wet_mask) ** 2).item())
    mom_y_mse = float(torch.mean((mom_y_residual * wet_mask) ** 2).item())
    return {
        'mass_mse': mass_mse,
        'mom_x_mse': mom_x_mse,
        'mom_y_mse': mom_y_mse,
        'smoothness_mse': smoothness_mse,
        'total_pde_loss': mass_mse + mom_x_mse + mom_y_mse + 0.01 * smoothness_mse,
    }


def compute_storm_surge_residual_metrics(
    pred_cwl_m: np.ndarray,
    tide_htp_m: np.ndarray,
    true_swl_m: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    """Scores implied non-tidal storm-surge residual (pred_cwl - tide_htp) against ADCIRC fields.swl."""
    pred_swl_m = np.asarray(pred_cwl_m, dtype=np.float64) - np.asarray(tide_htp_m, dtype=np.float64)
    return compute_elevation_metrics_cm(pred_swl_m, np.asarray(true_swl_m, dtype=np.float64), valid_mask)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_arm_checkpoint(ckpt_path: Path, tensor_dir: Path, split_meta: dict, expected_hashes: dict[str, str], device: torch.device) -> tuple[RecurrentSurgeUNet, dict, dict]:
    """Loads an experiment arm checkpoint strictly (native 19ch, 0 zero-padded weights) and checks train_manifest provenance."""
    ckpt_audit = audit_checkpoint(ckpt_path)
    manifest_path = ckpt_path.parent / 'train_manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing training provenance manifest: {manifest_path}")
    train_manifest = json.loads(manifest_path.read_text())

    if train_manifest.get('checkpoint_sha256', {}).get(ckpt_path.name) != ckpt_audit['sha256']:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch against {manifest_path}")
    if train_manifest.get('tensor_sha256') != expected_hashes:
        raise RuntimeError(f"Tensor SHA-256 mismatch in {manifest_path}")
    if train_manifest.get('split_meta') != split_meta:
        raise RuntimeError(f"Split metadata mismatch in {manifest_path}")
    if train_manifest.get('smoke_test') or train_manifest.get('warm_start') != 'scratch':
        raise RuntimeError(f"Invalid smoke/warm_start state in {manifest_path}")

    model = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3, mode='direct').to(device)
    load_info = verify_and_load_model(model, ckpt_path, device, allow_adapted_14to19=False)
    if load_info['weight_mode'] != 'strict_native' or load_info['untrained_zero_padded_params'] != 0:
        raise RuntimeError(f"Expected strict native 19ch checkpoint, got {load_info}")
    model.eval()
    return model, ckpt_audit, {'train_manifest': train_manifest, 'load_info': load_info}


def evaluate_storm_for_arm(
    arm_id: str,
    split_label: str,
    nc_path: Path,
    model: RecurrentSurgeUNet,
    device: torch.device,
    hours: int = 24,
    first_origin: int = MIN_HISTORY_HOURS,
    harmonic_min_history_hrs: float = 36.0,
    seed: int = 42,
) -> dict:
    """Runs all eligible complete 24h windows (`start_t = first_origin .. T - 1 - hours`) for one storm & arm."""
    set_reproducible_seed(seed)
    cube = _load_storm_cube_raw(nc_path)
    patch: DomainPatch = cube['patch']
    topo_raw = cube['topo_raw']
    topo_in = np.nan_to_num(topo_raw, nan=0.0).astype(np.float32)
    h_raw = cube['h_raw']
    u_raw = cube['u_raw']
    v_raw = cube['v_raw']
    wu_raw = np.nan_to_num(cube['wu_raw'], nan=0.0).astype(np.float32)
    wv_raw = np.nan_to_num(cube['wv_raw'], nan=0.0).astype(np.float32)
    msl_raw = np.nan_to_num(cube['msl_raw'], nan=STD_ATM_PA).astype(np.float32)
    pdef_raw = (STD_ATM_PA - msl_raw).astype(np.float32)
    times_raw = cube['times_raw']
    n_total = len(times_raw)

    full_ts = validate_hourly_timestamps(times_raw, start_t=0, requested_hrs=n_total - 1)
    if full_ts['has_timestamp_discontinuity']:
        raise ValueError(f"Timestamp discontinuity in {nc_path.name}")

    with xr.open_dataset(nc_path, engine='h5netcdf') as ds:
        has_htp = 'tide_htp' in ds.data_vars
        has_swl = 'surge_residual_h' in ds.data_vars
        htp_raw = ds['tide_htp'].values.astype(np.float32) if has_htp else None
        swl_raw = ds['surge_residual_h'].values.astype(np.float32) if has_swl else None
        event_id = str(ds.attrs.get('event_id', nc_path.stem.removeprefix('structured_surge_')))

    max_start_t = n_total - 1 - hours
    eligible_starts = list(range(first_origin, max_start_t + 1))
    if not eligible_starts:
        raise ValueError(f"{nc_path.name}: no complete {hours}h windows starting at >={first_origin}")

    static_ocean = np.isfinite(topo_raw) & (topo_raw < 0.0)
    shelf_40_base = static_ocean & (topo_raw > -40.0)
    shelf_10_base = static_ocean & (topo_raw > -10.0)

    static_geo_t = torch.from_numpy(build_static_geo_np(topo_in, patch)).unsqueeze(0).to(device)
    scale_fluid = torch.tensor([MAX_SURGE, MAX_VEL, MAX_VEL], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    fluid_all_t = torch.from_numpy(np.stack([
        np.nan_to_num(h_raw, nan=0.0),
        np.nan_to_num(u_raw, nan=0.0),
        np.nan_to_num(v_raw, nan=0.0),
    ], axis=1)).to(device=device, dtype=torch.float32)
    meteo_all_t = torch.from_numpy(np.stack([wu_raw, wv_raw, pdef_raw], axis=1)).to(device=device, dtype=torch.float32)
    t_hrs_np = ((times_raw - J2000_EPOCH) / np.timedelta64(1, 'h')).astype(np.float64)
    t_hrs_t = torch.from_numpy(t_hrs_np).to(device=device, dtype=torch.float64)

    dx_row_m, dy_m = patch.metric_spacings_m()
    dx_t = torch.from_numpy(dx_row_m[None, None, :, :]).to(device=device, dtype=torch.float32)
    dy_t = torch.tensor([[[[dy_m]]]], device=device, dtype=torch.float32)
    pinn_criterion = AutoregressivePINNLoss(dt=DT_SECONDS, dry_tolerance=DRY_TOLERANCE_M).to(device)

    lead_rows = []
    peak_rows = []
    window_snapshots = {}

    for st in eligible_starts:
        harm_res = fit_predict_causal_harmonic_tide(
            times_hist=times_raw[:st + 1],
            h_hist=h_raw[:st + 1],
            times_fut=times_raw[st + 1:st + 1 + hours],
            ocean_mask=static_ocean,
            min_history_hrs=harmonic_min_history_hrs,
        )
        harm_seq_m = harm_res['pred_h']
        if harm_seq_m is None:
            raise RuntimeError(f"Expected valid causal harmonic baseline at start_t={st} for {nc_path.name}, got {harm_res['status']}")

        curr_fluid_scaled = (fluid_all_t[st:st + 1] / scale_fluid).clone()
        hidden_state = None
        h0_ref = h_raw[st]
        init_utc = pd.Timestamp(times_raw[st]).strftime('%Y-%m-%dT%H:%M:%SZ')

        pred_seq_m = np.empty((hours, topo_raw.shape[0], topo_raw.shape[1]), dtype=np.float32)
        window_valid_all = static_ocean.copy()
        win_peak_swl_m = float(np.nanmax(np.abs(swl_raw[st + 1:st + 1 + hours, static_ocean]))) if has_swl else float('nan')

        with torch.inference_mode():
            for lead_h in range(1, hours + 1):
                t0_idx = st + lead_h - 1
                t1_idx = st + lead_h
                forcing_seq = build_forcing_seq(
                    static_geo_t,
                    meteo_all_t[t0_idx:t0_idx + 1],
                    meteo_all_t[t1_idx:t1_idx + 1],
                    t_hrs_t[t0_idx:t0_idx + 1],
                    SUBSTEPS_PER_HOUR,
                )
                pred_seq_scaled, hidden_state = model(forcing_seq, curr_fluid_scaled, hidden_state=hidden_state, return_hidden=True)

                pde_sums = {'mass_mse': 0.0, 'mom_x_mse': 0.0, 'mom_y_mse': 0.0, 'smoothness_mse': 0.0, 'total_pde_loss': 0.0}
                prev_sub = curr_fluid_scaled
                for sub_i in range(SUBSTEPS_PER_HOUR):
                    nxt_sub = pred_seq_scaled[:, sub_i]
                    res_sub = compute_decomposed_pde_residuals(pinn_criterion, nxt_sub, prev_sub, forcing_seq[:, sub_i], dx_t, dy_t)
                    for k in pde_sums:
                        pde_sums[k] += res_sub[k]
                    prev_sub = nxt_sub
                for k in pde_sums:
                    pde_sums[k] /= SUBSTEPS_PER_HOUR

                curr_fluid_scaled = pred_seq_scaled[:, -1]
                pred_h_m = (curr_fluid_scaled[0, 0].detach().cpu().numpy() * MAX_SURGE).astype(np.float32)
                pred_seq_m[lead_h - 1] = pred_h_m

                ref_h_m = h_raw[t1_idx]
                valid_mask, mask_counts = build_valid_ocean_mask(topo_raw, h0_ref, ref_h_m, dry_tolerance_m=DRY_TOLERANCE_M)
                window_valid_all &= valid_mask

                m_all = compute_elevation_metrics_cm(pred_h_m, ref_h_m, valid_mask)
                p_all = compute_elevation_metrics_cm(h0_ref, ref_h_m, valid_mask)
                hm_h = harm_seq_m[lead_h - 1]
                h_all = compute_elevation_metrics_cm(hm_h, ref_h_m, valid_mask)

                m40_mask = valid_mask & shelf_40_base
                m10_mask = valid_mask & shelf_10_base
                m_40 = compute_elevation_metrics_cm(pred_h_m, ref_h_m, m40_mask)
                p_40 = compute_elevation_metrics_cm(h0_ref, ref_h_m, m40_mask)
                h_40 = compute_elevation_metrics_cm(hm_h, ref_h_m, m40_mask)

                if np.any(m10_mask):
                    m_10 = compute_elevation_metrics_cm(pred_h_m, ref_h_m, m10_mask)
                    p_10 = compute_elevation_metrics_cm(h0_ref, ref_h_m, m10_mask)
                    h_10 = compute_elevation_metrics_cm(hm_h, ref_h_m, m10_mask)
                    m10_rmse, p10_rmse, h10_rmse = m_10['rmse_cm'], p_10['rmse_cm'], h_10['rmse_cm']
                    m10_n = m_10['n_valid_cells']
                else:
                    m10_rmse = p10_rmse = h10_rmse = float('nan')
                    m10_n = 0

                if has_htp and has_swl:
                    swl_true = swl_raw[t1_idx]
                    htp_true = htp_raw[t1_idx]
                    swl_m = compute_storm_surge_residual_metrics(pred_h_m, htp_true, swl_true, valid_mask)
                    swl_p = compute_storm_surge_residual_metrics(h0_ref, htp_true, swl_true, valid_mask)
                    swl_h = compute_storm_surge_residual_metrics(hm_h, htp_true, swl_true, valid_mask)
                    swl_40_m = compute_storm_surge_residual_metrics(pred_h_m, htp_true, swl_true, m40_mask)
                    swl_40_h = compute_storm_surge_residual_metrics(hm_h, htp_true, swl_true, m40_mask)
                    swl_mod_rmse, swl_mod_mae, swl_mod_bias = swl_m['rmse_cm'], swl_m['mae_cm'], swl_m['bias_cm']
                    swl_pers_rmse, swl_harm_rmse = swl_p['rmse_cm'], swl_h['rmse_cm']
                    swl_40_mod_rmse, swl_40_harm_rmse = swl_40_m['rmse_cm'], swl_40_h['rmse_cm']
                else:
                    swl_mod_rmse = swl_mod_mae = swl_mod_bias = swl_pers_rmse = swl_harm_rmse = float('nan')
                    swl_40_mod_rmse = swl_40_harm_rmse = float('nan')

                lead_rows.append({
                    'arm_id': arm_id,
                    'split': split_label,
                    'event_id': event_id,
                    'file': nc_path.name,
                    'start_t': int(st),
                    'lead_hr': int(lead_h),
                    't_target': int(t1_idx),
                    'init_time_utc': init_utc,
                    'valid_time_utc': pd.Timestamp(times_raw[t1_idx]).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'valid_ocean_cells': int(mask_counts['valid_ocean_cells']),
                    'shelf_lt40m_cells': int(m40_mask.sum()),
                    'shelf_lt10m_cells': int(m10_n),
                    'win_peak_swl_m': win_peak_swl_m,
                    'model_rmse_cm': m_all['rmse_cm'],
                    'model_mae_cm': m_all['mae_cm'],
                    'model_bias_cm': m_all['bias_cm'],
                    'persistence_rmse_cm': p_all['rmse_cm'],
                    'persistence_mae_cm': p_all['mae_cm'],
                    'persistence_bias_cm': p_all['bias_cm'],
                    'harmonic_rmse_cm': h_all['rmse_cm'],
                    'harmonic_mae_cm': h_all['mae_cm'],
                    'harmonic_bias_cm': h_all['bias_cm'],
                    'rel_red_vs_pers_pct': compute_relative_rmse_reduction_pct(m_all['rmse_cm'], p_all['rmse_cm']),
                    'rel_red_vs_harm_pct': compute_relative_rmse_reduction_pct(m_all['rmse_cm'], h_all['rmse_cm']),
                    'model_lt40m_rmse_cm': m_40['rmse_cm'],
                    'model_lt40m_mae_cm': m_40['mae_cm'],
                    'model_lt40m_bias_cm': m_40['bias_cm'],
                    'pers_lt40m_rmse_cm': p_40['rmse_cm'],
                    'harm_lt40m_rmse_cm': h_40['rmse_cm'],
                    'model_lt10m_rmse_cm': m10_rmse,
                    'pers_lt10m_rmse_cm': p10_rmse,
                    'harm_lt10m_rmse_cm': h10_rmse,
                    'surge_res_model_rmse_cm': swl_mod_rmse,
                    'surge_res_model_mae_cm': swl_mod_mae,
                    'surge_res_model_bias_cm': swl_mod_bias,
                    'surge_res_pers_rmse_cm': swl_pers_rmse,
                    'surge_res_harm_rmse_cm': swl_harm_rmse,
                    'surge_res_lt40m_model_rmse_cm': swl_40_mod_rmse,
                    'surge_res_lt40m_harm_rmse_cm': swl_40_harm_rmse,
                    'pde_mass_mse': pde_sums['mass_mse'],
                    'pde_mom_x_mse': pde_sums['mom_x_mse'],
                    'pde_mom_y_mse': pde_sums['mom_y_mse'],
                    'pde_smoothness_mse': pde_sums['smoothness_mse'],
                    'pde_total_loss': pde_sums['total_pde_loss'],
                })

        pers_seq_m = np.broadcast_to(h0_ref[None, :, :], pred_seq_m.shape)
        ref_seq_m = h_raw[st + 1:st + 1 + hours]
        pk = compute_window_peak_metrics(pred_seq_m, ref_seq_m, pers_seq_m, window_valid_all, harm_seq_m=harm_seq_m)
        # Nearshore <40m peak timing error
        shelf_win = window_valid_all & shelf_40_base
        if np.any(shelf_win):
            r_sh = ref_seq_m[:, shelf_win]
            p_sh = pred_seq_m[:, shelf_win]
            h_sh = harm_seq_m[:, shelf_win]
            pk['model_lt40m_pixel_peak_mae_cm'] = float(np.mean(np.abs(np.max(p_sh, axis=0) - np.max(r_sh, axis=0)) * 100.0))
            pk['harm_lt40m_pixel_peak_mae_cm'] = float(np.mean(np.abs(np.max(h_sh, axis=0) - np.max(r_sh, axis=0)) * 100.0))
            pk['model_lt40m_peak_timing_mae_hr'] = float(np.mean(np.abs(np.argmax(p_sh, axis=0) - np.argmax(r_sh, axis=0))))
            pk['harm_lt40m_peak_timing_mae_hr'] = float(np.mean(np.abs(np.argmax(h_sh, axis=0) - np.argmax(r_sh, axis=0))))
            max_px = int(np.argmax(np.max(r_sh, axis=0)))
            pk['ref_max_shelf_timing_hr'] = int(np.argmax(r_sh[:, max_px])) + 1
            pk['model_max_shelf_timing_err_hr'] = int(np.argmax(p_sh[:, max_px]) - np.argmax(r_sh[:, max_px]))
            pk['harm_max_shelf_timing_err_hr'] = int(np.argmax(h_sh[:, max_px]) - np.argmax(r_sh[:, max_px]))
        pk.update({
            'arm_id': arm_id,
            'split': split_label,
            'event_id': event_id,
            'file': nc_path.name,
            'start_t': int(st),
            'init_time_utc': init_utc,
            'win_peak_swl_m': win_peak_swl_m,
        })
        peak_rows.append(pk)
        window_snapshots[st] = {
            'pred_24h_m': pred_seq_m[-1].copy(),
            'ref_24h_m': ref_seq_m[-1].copy(),
            'harm_24h_m': harm_seq_m[-1].copy(),
            'pers_24h_m': h0_ref.copy(),
            'swl_24h_m': swl_raw[st + hours].copy() if has_swl else None,
            'htp_24h_m': htp_raw[st + hours].copy() if has_htp else None,
            'topo_m': topo_raw.copy(),
            'valid_mask': window_valid_all.copy(),
            'patch': patch.to_attrs(),
            'valid_time_utc': pd.Timestamp(times_raw[st + hours]).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'init_time_utc': init_utc,
            'start_t': int(st),
            'win_peak_swl_m': win_peak_swl_m,
        }

    return {
        'event_id': event_id,
        'patch': patch.to_attrs(),
        'lead_rows': lead_rows,
        'peak_rows': peak_rows,
        'window_snapshots': window_snapshots,
        'eligible_starts': eligible_starts,
    }


def _collect_histories(ckpt_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_dfs, val_dfs = [], []
    for arm in ARM_ORDER:
        tcsv = ckpt_root / arm / 'training_history.csv'
        vcsv = ckpt_root / arm / 'validation_history.csv'
        if tcsv.exists():
            d = pd.read_csv(tcsv)
            d.insert(0, 'arm_id', arm)
            tr_dfs.append(d)
        if vcsv.exists():
            d = pd.read_csv(vcsv)
            d.insert(0, 'arm_id', arm)
            val_dfs.append(d)
    return pd.concat(tr_dfs, ignore_index=True), pd.concat(val_dfs, ignore_index=True)


def _save_phase4_figures(
    fig_dir: Path,
    tr_hist: pd.DataFrame,
    val_hist: pd.DataFrame,
    df_lead: pd.DataFrame,
    df_nearshore: pd.DataFrame,
    df_sens: pd.DataFrame,
    test_peak_snaps: dict[str, dict],
    test_event_id: str,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training & Validation Curves
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), constrained_layout=True)
    for arm in ARM_ORDER:
        col = ARM_COLORS[arm]
        lbl = ARM_SHORT[arm]
        t_sub = tr_hist[tr_hist['arm_id'] == arm].sort_values('epoch')
        v_sub = val_hist[val_hist['arm_id'] == arm].sort_values('epoch')
        axes[0].plot(t_sub['epoch'], t_sub['avg_data_loss'], marker='o', markersize=3.5, color=col, label=lbl)
        axes[1].plot(v_sub['epoch'], v_sub['val_12h_rollout_data_loss'], marker='o', markersize=3.5, color=col, label=lbl)
        axes[2].plot(t_sub['epoch'], t_sub['avg_pde_loss'], marker='o', markersize=3.5, color=col, label=lbl)
    axes[0].set_title('Train 1-Step Data Loss (MSE)')
    axes[1].set_title('Validation 12h Rollout Data Loss (MSE)')
    axes[2].set_title('Train Physics PDE Loss Mean')
    axes[2].set_yscale('log')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(fig_dir / 'training_and_validation_curves_2x2.png', dpi=200)
    plt.close(fig)

    # 2. Horizon RMSE (Val vs Test)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True, sharey=False)
    for ax, split_lbl, ttl in (
        (axes[0], 'val', 'Held-Out Validation Storm (+1..+24h)'),
        (axes[1], 'test', 'Independent Untouched Test Storm (+1..+24h)'),
    ):
        sub_s = df_lead[df_lead['split'] == split_lbl]
        for arm in ARM_ORDER:
            g = sub_s[sub_s['arm_id'] == arm].groupby('lead_hr')['model_rmse_cm'].mean()
            ax.plot(g.index, g.values, color=ARM_COLORS[arm], linewidth=2.0, label=ARM_SHORT[arm])
        ref_arm = sub_s[sub_s['arm_id'] == ARM_ORDER[0]]
        gp = ref_arm.groupby('lead_hr')['persistence_rmse_cm'].mean()
        gh = ref_arm.groupby('lead_hr')['harmonic_rmse_cm'].mean()
        ax.plot(gp.index, gp.values, color='#d62728', linestyle='--', linewidth=1.6, label='Persistence')
        ax.plot(gh.index, gh.values, color='#17becf', linestyle='-.', linewidth=1.8, label='Causal Harmonic')
        ax.set_title(ttl)
        ax.set_xlabel('Lead Time (hours)')
        ax.set_ylabel('Mean RMSE (cm)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(fig_dir / 'horizon_ablation_comparison_val_test.png', dpi=200)
    plt.close(fig)

    # 3. Independent Test Peak +24h Spatial Maps
    if test_peak_snaps and 'D_pinn_pushforward' in test_peak_snaps:
        sD = test_peak_snaps['D_pinn_pushforward']
        mask = sD['valid_mask']
        p = sD['patch']
        c_lat, c_lon, span = float(p['center_lat']), float(p['center_lon']), float(p['span_deg'])
        extent = [c_lon - 0.5 * span, c_lon + 0.5 * span, c_lat - 0.5 * span, c_lat + 0.5 * span]

        ref_cm = np.ma.masked_where(~mask, sD['ref_24h_m'] * 100.0)
        fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5), constrained_layout=True)
        errs = {
            'Arm A (Data, k=0)': np.ma.masked_where(~mask, (test_peak_snaps['A_data_no_rollout']['pred_24h_m'] - sD['ref_24h_m']) * 100.0),
            'Arm B (PINN, k=0)': np.ma.masked_where(~mask, (test_peak_snaps['B_pinn_no_rollout']['pred_24h_m'] - sD['ref_24h_m']) * 100.0),
            'Arm C (Data, Push)': np.ma.masked_where(~mask, (test_peak_snaps['C_data_pushforward']['pred_24h_m'] - sD['ref_24h_m']) * 100.0),
            'Arm D (PINN, Push)': np.ma.masked_where(~mask, (sD['pred_24h_m'] - sD['ref_24h_m']) * 100.0),
            'Causal Harmonic': np.ma.masked_where(~mask, (sD['harm_24h_m'] - sD['ref_24h_m']) * 100.0),
        }
        elim = max(float(np.max(np.abs(v))) for v in errs.values())
        panels = [('Ref ADCIRC CWL (cm)', ref_cm, 'viridis', float(ref_cm.min()), float(ref_cm.max()))]
        for lbl, arr in errs.items():
            rmse = float(np.sqrt(np.mean(arr.compressed() ** 2)))
            panels.append((f"{lbl} Err\nRMSE={rmse:.2f} cm", arr, 'RdBu_r', -elim, elim))

        for ax, (ttl, arr, cmap_n, c0, c1) in zip(axes.ravel(), panels):
            ax.set_facecolor('#d9d9d9')
            im = ax.imshow(arr, origin='lower', extent=extent, cmap=cmap_n, vmin=c0, vmax=c1)
            ax.set_title(ttl, fontsize=9.5)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        fig.suptitle(f"Independent Test Storm {test_event_id} | Peak +24h ({sD['valid_time_utc']}, start_t={sD['start_t']})", fontsize=11.5)
        fig.savefig(fig_dir / 'test_storm_peak_24h_spatial_maps.png', dpi=200)
        plt.close(fig)

    # 4. Nearshore (<40m / <10m) & Storm-Surge Residual Bar Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), constrained_layout=True)
    for ax, split_lbl, ttl in (
        (axes[0], 'val', 'Validation Storm: Nearshore & Surge-Residual RMSE (cm)'),
        (axes[1], 'test', 'Independent Test Storm: Nearshore & Surge-Residual RMSE (cm)'),
    ):
        sub = df_nearshore[df_nearshore['split'] == split_lbl]
        methods = list(ARM_ORDER) + ['Persistence', 'Harmonic']
        x = np.arange(len(methods))
        w = 0.25
        v_40 = [float(sub.loc[sub['method'] == m, 'nearshore_lt40m_rmse_cm'].iloc[0]) for m in methods]
        v_10 = [float(sub.loc[sub['method'] == m, 'nearshore_lt10m_rmse_cm'].iloc[0]) for m in methods]
        v_swl = [float(sub.loc[sub['method'] == m, 'surge_residual_rmse_cm'].iloc[0]) for m in methods]
        ax.bar(x - w, v_40, width=w, label='Nearshore <40m CWL RMSE', color='#1f77b4')
        ax.bar(x, v_10, width=w, label='Nearshore <10m CWL RMSE', color='#ff7f0e')
        ax.bar(x + w, v_swl, width=w, label='Storm-Surge Residual (SWL) RMSE', color='#2ca02c')
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_SHORT.get(m, m) for m in methods], rotation=20, ha='right', fontsize=8)
        ax.set_ylabel('Mean RMSE across +1..+24h (cm)')
        ax.set_title(ttl)
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(fig_dir / 'nearshore_and_surge_residual_bars.png', dpi=200)
    plt.close(fig)

    # 5. Initial-State Perturbation Sensitivity (4 Arms)
    if not df_sens.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), constrained_layout=True, sharey=True)
        for ax, sig in ((axes[0], 5.0), (axes[1], 10.0)):
            sub_s = df_sens[df_sens['noise_sigma_cm'] == sig]
            for arm in ARM_ORDER:
                a_sub = sub_s[sub_s['arm_id'] == arm].sort_values('lead_hr')
                ax.plot(a_sub['lead_hr'], a_sub['mean_delta_rmse_cm'], color=ARM_COLORS[arm], linewidth=2.0, label=ARM_SHORT[arm])
                ax.fill_between(
                    a_sub['lead_hr'],
                    a_sub['mean_delta_rmse_cm'] - a_sub['sd_delta_rmse_cm'],
                    a_sub['mean_delta_rmse_cm'] + a_sub['sd_delta_rmse_cm'],
                    color=ARM_COLORS[arm], alpha=0.14,
                )
            ax.axhline(0.0, color='black', linestyle='--', linewidth=0.9)
            ax.set_title(f'Initial h0 Perturbation (sigma = {sig:.0f} cm, 5 seeds)')
            ax.set_xlabel('Lead Time (hours)')
            ax.set_ylabel('Paired Delta RMSE vs Exact h0 (cm)')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        fig.savefig(fig_dir / 'initial_state_sensitivity_4arms.png', dpi=200)
        plt.close(fig)


def evaluate_all_arms(
    ckpt_root: Path,
    tensor_dir: Path,
    out_dir: Path,
    hours: int = 24,
    first_origin: int = MIN_HISTORY_HOURS,
    seed: int = 42,
    run_cli_gate: bool = True,
) -> dict:
    """Runs complete Phase 4 quantitative evaluation across A, B, C, D and generates report & figures."""
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    tensor_files = sorted(Path(tensor_dir).glob('structured_surge_*.nc'))
    train_files, val_files, test_files, split_meta = split_by_canonical_storm_id(tensor_files)
    split_overlap = check_split_storm_overlap(train_files, val_files, test_paths=test_files)
    if split_overlap['has_storm_leakage'] or split_overlap['unresolved_files']:
        raise RuntimeError(f"Unsafe storm split detected: {split_overlap}")

    tensor_hashes = {p.name: _sha256_file(p) for p in tensor_files}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    arm_audits = {}
    all_lead_rows = []
    all_peak_rows = []
    runtime_rows = []
    sens_summary_rows = []
    sens_seed_rows = []
    cli_gate_results = {}

    # Pick peak-surge start_t on the test storm for spatial snapshot & sensitivity test
    test_file = test_files[0]
    with xr.open_dataset(test_file, engine='h5netcdf') as tds:
        t_swl = tds['surge_residual_h'].values
        t_oc = tds['topo'].values < 0.0
        n_tot = tds.sizes['time']
        max_st = n_tot - 1 - hours
        eligible_test = list(range(first_origin, max_st + 1))
        peak_test_st = max(eligible_test, key=lambda st: float(np.max(np.abs(t_swl[st + 1:st + 1 + hours, t_oc]))))
        test_event_id = str(tds.attrs.get('event_id', test_file.stem))

    test_peak_snaps = {}

    for arm in ARM_ORDER:
        ckpt_path = Path(ckpt_root) / arm / 'global_surge_unet_best.pt'
        model, ckpt_audit, prov = verify_arm_checkpoint(ckpt_path, Path(tensor_dir), split_meta, tensor_hashes, device)
        arm_audits[arm] = {
            'checkpoint_path': str(ckpt_path),
            'sha256': ckpt_audit['sha256'],
            'param_count': ckpt_audit['param_count'],
            'in_conv_shape': ckpt_audit['in_conv_shape'],
            'weight_mode': prov['load_info']['weight_mode'],
            'untrained_zero_padded_params': prov['load_info']['untrained_zero_padded_params'],
            'training_windows': prov['train_manifest'].get('training_windows'),
            'validation_windows': prov['train_manifest'].get('validation_windows'),
            'config': prov['train_manifest']['config'],
            'best_val_12h_loss': min(r['val_12h_rollout_data_loss'] for r in pd.read_csv(ckpt_path.parent / 'validation_history.csv').to_dict('records')),
        }

        for split_lbl, files_list in (('val', val_files), ('test', test_files)):
            for f_path in files_list:
                logging.info(f"[eval] {arm} | split={split_lbl} | {f_path.name}...")
                ev_res = evaluate_storm_for_arm(
                    arm_id=arm,
                    split_label=split_lbl,
                    nc_path=f_path,
                    model=model,
                    device=device,
                    hours=hours,
                    first_origin=first_origin,
                    seed=seed,
                )
                all_lead_rows.extend(ev_res['lead_rows'])
                all_peak_rows.extend(ev_res['peak_rows'])
                if split_lbl == 'test' and f_path == test_file:
                    test_peak_snaps[arm] = ev_res['window_snapshots'][peak_test_st]

        # Runtime & GPU memory benchmark (20 repeats for Arm D, 5 repeats for A/B/C verification)
        n_reps = 20 if arm == 'D_pinn_pushforward' else 5
        rt_sum, _ = benchmark_rollout_runtime(
            nc_path=test_file,
            model=model,
            device=device,
            rollout_hrs=hours,
            start_t=peak_test_st,
            warmup_repeats=3,
            timed_repeats=n_reps,
        )
        rt_sum['arm_id'] = arm
        rt_sum['test_file'] = test_file.name
        rt_sum['start_t'] = peak_test_st
        runtime_rows.append(rt_sum)

        # Initial-state perturbation sensitivity (5 cm & 10 cm, 5 seeds)
        s_agg, s_raw = run_initial_state_sensitivity(
            nc_path=test_file,
            model=model,
            device=device,
            rollout_hrs=hours,
            start_t=peak_test_st,
        )
        for r in s_agg:
            r['arm_id'] = arm
            r['event_id'] = test_event_id
            r['start_t'] = peak_test_st
            sens_summary_rows.append(r)
        for r in s_raw:
            r['arm_id'] = arm
            r['event_id'] = test_event_id
            r['start_t'] = peak_test_st
            sens_seed_rows.append(r)

        if run_cli_gate:
            cli_out = out_dir / f"cli_val_{arm}"
            cmd = [
                sys.executable, str(repo_root / 'ai_engine' / 'eval_rollout.py'),
                '--benchmark', '--mode', 'direct', '--split', 'val',
                '--tensor-dir', str(tensor_dir), '--start-t', str(first_origin),
                '--hours', str(hours), '--seed', str(seed),
                '--checkpoint', str(ckpt_path), '--output-dir', str(cli_out),
                '--extended-horizons',
            ]
            proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
            cli_gate_results[arm] = {'returncode': int(proc.returncode), 'output_dir': str(cli_out)}
            if proc.returncode != 0:
                raise RuntimeError(f"eval_rollout.py CLI val gate failed for {arm}: {proc.stderr[-400:]}")

    df_lead = pd.DataFrame(all_lead_rows)
    df_peak = pd.DataFrame(all_peak_rows)

    # Storm-equal horizon summary for +1, +6, +12, +24h
    horizon_rows = []
    for split_lbl in ('val', 'test'):
        for lh in (1, 6, 12, 24):
            for arm in ARM_ORDER:
                sub = df_lead[(df_lead['split'] == split_lbl) & (df_lead['arm_id'] == arm) & (df_lead['lead_hr'] == lh)]
                ps = sub.groupby('event_id', as_index=False).mean(numeric_only=True)
                horizon_rows.append({
                    'split': split_lbl,
                    'lead_hr': int(lh),
                    'arm_id': arm,
                    'n_storms': int(len(ps)),
                    'n_windows': int(len(sub)),
                    'model_rmse_mean_cm': float(ps['model_rmse_cm'].mean()),
                    'model_rmse_median_cm': float(sub['model_rmse_cm'].median()),
                    'model_rmse_p95_cm': float(np.percentile(sub['model_rmse_cm'], 95)),
                    'model_rmse_worst_cm': float(sub['model_rmse_cm'].max()),
                    'model_mae_mean_cm': float(ps['model_mae_cm'].mean()),
                    'model_bias_mean_cm': float(ps['model_bias_cm'].mean()),
                    'persistence_rmse_mean_cm': float(ps['persistence_rmse_cm'].mean()),
                    'persistence_mae_mean_cm': float(ps['persistence_mae_cm'].mean()),
                    'persistence_bias_mean_cm': float(ps['persistence_bias_cm'].mean()),
                    'harmonic_rmse_mean_cm': float(ps['harmonic_rmse_cm'].mean()),
                    'harmonic_mae_mean_cm': float(ps['harmonic_mae_cm'].mean()),
                    'harmonic_bias_mean_cm': float(ps['harmonic_bias_cm'].mean()),
                    'rel_red_vs_pers_pct': compute_relative_rmse_reduction_pct(float(ps['model_rmse_cm'].mean()), float(ps['persistence_rmse_cm'].mean())),
                    'rel_red_vs_harm_pct': compute_relative_rmse_reduction_pct(float(ps['model_rmse_cm'].mean()), float(ps['harmonic_rmse_cm'].mean())),
                    'surge_res_model_rmse_cm': float(ps['surge_res_model_rmse_cm'].mean()),
                    'surge_res_harm_rmse_cm': float(ps['surge_res_harm_rmse_cm'].mean()),
                    'model_lt40m_rmse_cm': float(ps['model_lt40m_rmse_cm'].mean()),
                    'harm_lt40m_rmse_cm': float(ps['harm_lt40m_rmse_cm'].mean()),
                    'pde_total_loss': float(ps['pde_total_loss'].mean()),
                })

    # Nearshore and Storm-Surge Residual Pooled (+1..+24h) Table
    nearshore_rows = []
    for split_lbl in ('val', 'test'):
        for arm in ARM_ORDER:
            sub = df_lead[(df_lead['split'] == split_lbl) & (df_lead['arm_id'] == arm)]
            ps = sub.groupby('event_id', as_index=False).mean(numeric_only=True)
            nearshore_rows.append({
                'split': split_lbl,
                'method': arm,
                'n_windows': int(len(sub) // 24),
                'cwl_rmse_cm': float(ps['model_rmse_cm'].mean()),
                'cwl_mae_cm': float(ps['model_mae_cm'].mean()),
                'cwl_bias_cm': float(ps['model_bias_cm'].mean()),
                'nearshore_lt40m_rmse_cm': float(ps['model_lt40m_rmse_cm'].mean()),
                'nearshore_lt10m_rmse_cm': float(ps['model_lt10m_rmse_cm'].mean()),
                'surge_residual_rmse_cm': float(ps['surge_res_model_rmse_cm'].mean()),
                'surge_residual_mae_cm': float(ps['surge_res_model_mae_cm'].mean()),
                'surge_residual_bias_cm': float(ps['surge_res_model_bias_cm'].mean()),
                'surge_residual_lt40m_rmse_cm': float(ps['surge_res_lt40m_model_rmse_cm'].mean()),
            })
        ref_sub = df_lead[(df_lead['split'] == split_lbl) & (df_lead['arm_id'] == ARM_ORDER[0])]
        ref_ps = ref_sub.groupby('event_id', as_index=False).mean(numeric_only=True)
        nearshore_rows.append({
            'split': split_lbl,
            'method': 'Persistence',
            'n_windows': int(len(ref_sub) // 24),
            'cwl_rmse_cm': float(ref_ps['persistence_rmse_cm'].mean()),
            'cwl_mae_cm': float(ref_ps['persistence_mae_cm'].mean()),
            'cwl_bias_cm': float(ref_ps['persistence_bias_cm'].mean()),
            'nearshore_lt40m_rmse_cm': float(ref_ps['pers_lt40m_rmse_cm'].mean()),
            'nearshore_lt10m_rmse_cm': float(ref_ps['pers_lt10m_rmse_cm'].mean()),
            'surge_residual_rmse_cm': float(ref_ps['surge_res_pers_rmse_cm'].mean()),
            'surge_residual_mae_cm': float('nan'),
            'surge_residual_bias_cm': float('nan'),
            'surge_residual_lt40m_rmse_cm': float('nan'),
        })
        nearshore_rows.append({
            'split': split_lbl,
            'method': 'Harmonic',
            'n_windows': int(len(ref_sub) // 24),
            'cwl_rmse_cm': float(ref_ps['harmonic_rmse_cm'].mean()),
            'cwl_mae_cm': float(ref_ps['harmonic_mae_cm'].mean()),
            'cwl_bias_cm': float(ref_ps['harmonic_bias_cm'].mean()),
            'nearshore_lt40m_rmse_cm': float(ref_ps['harm_lt40m_rmse_cm'].mean()),
            'nearshore_lt10m_rmse_cm': float(ref_ps['harm_lt10m_rmse_cm'].mean()),
            'surge_residual_rmse_cm': float(ref_ps['surge_res_harm_rmse_cm'].mean()),
            'surge_residual_mae_cm': float('nan'),
            'surge_residual_bias_cm': float('nan'),
            'surge_residual_lt40m_rmse_cm': float(ref_ps['surge_res_lt40m_harm_rmse_cm'].mean()),
        })

    # Decomposed PDE Residuals Table
    pde_rows = []
    for split_lbl in ('val', 'test'):
        for arm in ARM_ORDER:
            sub = df_lead[(df_lead['split'] == split_lbl) & (df_lead['arm_id'] == arm)]
            pde_rows.append({
                'split': split_lbl,
                'arm_id': arm,
                'pde_total_loss': float(sub['pde_total_loss'].mean()),
                'pde_mass_mse': float(sub['pde_mass_mse'].mean()),
                'pde_mom_x_mse': float(sub['pde_mom_x_mse'].mean()),
                'pde_mom_y_mse': float(sub['pde_mom_y_mse'].mean()),
                'pde_smoothness_mse': float(sub['pde_smoothness_mse'].mean()),
            })

    # Peak Elevation & Timing Summary Table
    peak_sum_rows = []
    for split_lbl in ('val', 'test'):
        for arm in ARM_ORDER:
            sub = df_peak[(df_peak['split'] == split_lbl) & (df_peak['arm_id'] == arm)]
            peak_sum_rows.append({
                'split': split_lbl,
                'arm_id': arm,
                'n_windows': int(len(sub)),
                'model_domain_peak_err_mean_cm': float(sub['model_domain_peak_err_cm'].mean()),
                'model_domain_peak_abs_err_mean_cm': float(np.abs(sub['model_domain_peak_err_cm']).mean()),
                'harm_domain_peak_abs_err_mean_cm': float(np.abs(sub['harmonic_domain_peak_err_cm']).mean()),
                'model_pixel_peak_mae_cm': float(sub['model_pixel_peak_mae_cm'].mean()),
                'harm_pixel_peak_mae_cm': float(sub['harmonic_pixel_peak_mae_cm'].mean()),
                'pers_pixel_peak_mae_cm': float(sub['pers_pixel_peak_mae_cm'].mean()),
                'model_domain_peak_timing_abs_err_hr': float(np.abs(sub['model_domain_peak_timing_err_hr']).mean()),
                'harm_domain_peak_timing_abs_err_hr': float(np.abs(sub['harmonic_domain_peak_timing_err_hr']).mean()),
                'model_pixel_abs_peak_timing_mae_hr': float(sub['model_pixel_abs_peak_timing_mae_hr'].mean()),
                'harm_pixel_abs_peak_timing_mae_hr': float(sub['harmonic_pixel_abs_peak_timing_mae_hr'].mean()),
                'model_lt40m_pixel_peak_mae_cm': float(sub['model_lt40m_pixel_peak_mae_cm'].mean()),
                'harm_lt40m_pixel_peak_mae_cm': float(sub['harm_lt40m_pixel_peak_mae_cm'].mean()),
                'model_lt40m_peak_timing_mae_hr': float(sub['model_lt40m_peak_timing_mae_hr'].mean()),
                'harm_lt40m_peak_timing_mae_hr': float(sub['harm_lt40m_peak_timing_mae_hr'].mean()),
            })

    tr_hist, val_hist = _collect_histories(Path(ckpt_root))
    df_nearshore = pd.DataFrame(nearshore_rows)
    df_sens = pd.DataFrame(sens_summary_rows)

    _save_phase4_figures(fig_dir, tr_hist, val_hist, df_lead, df_nearshore, df_sens, test_peak_snaps, test_event_id)

    # Save CSVs & manifests
    _write_csv(out_dir / 'window_metrics_raw.csv', all_lead_rows)
    _write_csv(out_dir / 'peak_metrics_raw.csv', all_peak_rows)
    _write_csv(out_dir / 'horizon_metrics_by_split.csv', horizon_rows)
    _write_csv(out_dir / 'nearshore_and_surge_residual_summary.csv', nearshore_rows)
    _write_csv(out_dir / 'pde_residuals_decomposed.csv', pde_rows)
    _write_csv(out_dir / 'peak_metrics_summary.csv', peak_sum_rows)
    _write_csv(out_dir / 'runtime_gpu_benchmark.csv', runtime_rows)
    _write_csv(out_dir / 'sensitivity_4arms_summary.csv', sens_summary_rows)
    _write_csv(out_dir / 'sensitivity_4arms_per_seed.csv', sens_seed_rows)
    tr_hist.to_csv(out_dir / 'training_histories_combined.csv', index=False)
    val_hist.to_csv(out_dir / 'validation_histories_combined.csv', index=False)

    ds_manifest_src = Path(tensor_dir) / 'dataset_manifest.json'
    if ds_manifest_src.exists():
        (out_dir / 'dataset_manifest.json').write_text(ds_manifest_src.read_text())

    env_info = _gather_env_git_hardware(repo_root)
    eval_manifest = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'ckpt_root': str(ckpt_root),
        'tensor_dir': str(tensor_dir),
        'hours': int(hours),
        'first_origin': int(first_origin),
        'seed': int(seed),
        'peak_test_origin': {'event_id': test_event_id, 'file': test_file.name, 'start_t': int(peak_test_st)},
        'environment': env_info,
        'split_meta': split_meta,
        'split_overlap_audit': split_overlap,
        'tensor_sha256': tensor_hashes,
        'arm_audits': arm_audits,
        'cli_val_gates': cli_gate_results,
    }
    (out_dir / 'phase3_phase4_manifest.json').write_text(json.dumps(eval_manifest, indent=2, default=str))

    report_md = _format_phase3_phase4_report(
        out_dir=out_dir,
        ckpt_root=Path(ckpt_root),
        tensor_dir=Path(tensor_dir),
        eval_manifest=eval_manifest,
        horizon_rows=horizon_rows,
        nearshore_rows=nearshore_rows,
        peak_sum_rows=peak_sum_rows,
        pde_rows=pde_rows,
        runtime_rows=runtime_rows,
        sens_rows=sens_summary_rows,
        dataset_manifest=json.loads(ds_manifest_src.read_text()) if ds_manifest_src.exists() else {},
    )
    (out_dir / 'phase3_phase4_report.md').write_text(report_md)
    logging.info(f"Phase 3 & 4 evaluation package saved -> {out_dir}")
    return eval_manifest


def _format_phase3_phase4_report(
    out_dir: Path,
    ckpt_root: Path,
    tensor_dir: Path,
    eval_manifest: dict,
    horizon_rows: list[dict],
    nearshore_rows: list[dict],
    peak_sum_rows: list[dict],
    pde_rows: list[dict],
    runtime_rows: list[dict],
    sens_rows: list[dict],
    dataset_manifest: dict,
) -> str:
    env = eval_manifest['environment']
    split = eval_manifest['split_meta']
    df_h = pd.DataFrame(horizon_rows)
    df_n = pd.DataFrame(nearshore_rows)
    df_pk = pd.DataFrame(peak_sum_rows)
    df_pde = pd.DataFrame(pde_rows)
    df_rt = pd.DataFrame(runtime_rows)
    df_sens = pd.DataFrame(sens_rows)

    lines = [
        "# STORM-GRID Phase 3 & Phase 4 Report: Native 19-Channel Bay of Bengal Cyclone Training & Controlled 2x2 Ablation",
        "",
        f"- **Generated (UTC):** `{eval_manifest['generated_utc']}`",
        f"- **Git Revision:** `{env['git_head_commit']}` (`{env['git_remote_origin']}`)",
        f"- **Hardware:** `{env['hardware'].get('device_name', 'CPU')}` | Python `{env['python_version']}` | PyTorch `{env['pytorch_version']}`",
        f"- **Architecture:** Native 19-channel `RecurrentSurgeUNet(in_channels=19, out_channels=3, mode='direct')` (`7,093,315` parameters, `dt = 300s`, `12` sub-steps/hr)",
        f"- **Checkpoint Policy:** Strict native loading (`strict=True`, `0` missing/unexpected keys, `0` zero-padded weights); legacy 14-channel checkpoints (`surge_unet_weights_epoch_1..10.pt`) preserved untouched.",
        f"- **Canonical Storm Split (`train / val / test`):** Train `{split['train_ids']}` | Val `{split['val_ids']}` | Independent Test `{split['test_ids']}` (`has_storm_leakage = False`).",
        "",
        "## 1. Phase 2->3 Dataset Summary (Pre-Landfall 73h STOFS-2D-Global + Same-Cycle 0.25 deg GFS)",
        "",
        "| Storm (`event_id`) | Cycle UTC | Patch (`span_deg`) | Ocean / Shelf <40m Cells | Min MSL (hPa) | Max Wind (m/s) | Peak SWL t36..72 (m) | CWL-HTP-SWL Diff (cm) | Split |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    split_lookup = {}
    for sname, key in (('train', 'train_ids'), ('val', 'val_ids'), ('test', 'test_ids')):
        for gid in split[key]:
            for fn in split['canonical_groups'][gid]:
                split_lookup[fn] = sname
    for sim in dataset_manifest.get('simulations', []):
        lines.append(
            f"| `{sim['event_id']}` | `{sim['cycle_utc']}` | `{sim['patch_id']}` ({sim['span_deg']:.1f}°) | "
            f"{sim['ocean_cells']} / {sim['shelf_lt40m_cells']} | {sim['min_msl_hpa']:.1f} | {sim['max_wind_ms']:.2f} | "
            f"{sim['peak_swl_target_t36_72_m']:.3f} | {sim['cwl_minus_htp_vs_swl_grid_max_diff_cm']:.4f} | `{split_lookup.get(sim['file'], '?')}` |"
        )

    lines.extend([
        "",
        "All cubes use true ADCIRC velocities (`velocity_is_synthetic_fallback = 0`), varying same-cycle GFS pressure (`msl_is_fallback_constant = 0`), causal per-hour wet-node linear interpolation, native ADCIRC depth (`topo_is_synthetic = 0`), and operational companion tidal (`tide_htp`) and storm-surge residual (`surge_residual_h`) references.",
        "",
        "## 2. Phase 3 Training Provenance (`seed = 42`, `--no-warm-start`, `15` epochs, `batch_size = 2`)",
        "",
        "| Arm | Config | PDE Weight | Pushforward | Best Val 12h Loss | Strict Native SHA-256 (first 16) |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ])
    for arm in ARM_ORDER:
        a = eval_manifest['arm_audits'][arm]
        lines.append(
            f"| `{arm}` | {ARM_SHORT[arm]} | `{a['config']['pde_weight']}` | `{a['config']['enable_pushforward']}` | "
            f"{a['best_val_12h_loss']:.6f} | `{a['sha256'][:16]}...` ({a['param_count']:,} params, 0 zero-padded) |"
        )

    for split_lbl, split_title in (
        ('val', 'Held-Out Validation Split (Used for Best-Epoch Selection)'),
        ('test', 'Independent Test Split (Completely Untouched During Training & Model Selection)'),
    ):
        lines.extend([
            "",
            f"## 3. Horizon Error Metrics (+1, +6, +12, +24h) — {split_title}",
            "",
            "| Lead | Arm | CWL RMSE Mean (Med / P95 / Worst) cm | MAE cm | Bias cm | Persist RMSE cm | Harmonic RMSE cm | Surge-Res RMSE cm |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        sub = df_h[df_h['split'] == split_lbl]
        for _, r in sub.iterrows():
            lines.append(
                f"| +{int(r['lead_hr'])}h | `{r['arm_id']}` | "
                f"{r['model_rmse_mean_cm']:.2f} ({r['model_rmse_median_cm']:.2f} / {r['model_rmse_p95_cm']:.2f} / {r['model_rmse_worst_cm']:.2f}) | "
                f"{r['model_mae_mean_cm']:.2f} | {r['model_bias_mean_cm']:+.2f} | "
                f"{r['persistence_rmse_mean_cm']:.2f} | {r['harmonic_rmse_mean_cm']:.2f} | {r['surge_res_model_rmse_cm']:.2f} |"
            )

    lines.extend([
        "",
        "## 4. Pooled (+1..+24h) Nearshore (<40m / <10m) & Storm-Surge Residual Error (cm)",
        "",
        "| Split | Method | All-Ocean CWL RMSE | Nearshore <40m RMSE | Nearshore <10m RMSE | Surge-Residual (SWL) RMSE | Surge-Residual Bias | Nearshore <40m SWL RMSE |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in df_n.iterrows():
        swl_b = f"{r['surge_residual_bias_cm']:+.2f}" if np.isfinite(r['surge_residual_bias_cm']) else "—"
        swl_40 = f"{r['surge_residual_lt40m_rmse_cm']:.2f}" if np.isfinite(r['surge_residual_lt40m_rmse_cm']) else "—"
        lt10 = f"{r['nearshore_lt10m_rmse_cm']:.2f}" if np.isfinite(r['nearshore_lt10m_rmse_cm']) else "—"
        lines.append(
            f"| `{r['split']}` | `{r['method']}` | {r['cwl_rmse_cm']:.2f} | {r['nearshore_lt40m_rmse_cm']:.2f} | "
            f"{lt10} | {r['surge_residual_rmse_cm']:.2f} | {swl_b} | {swl_40} |"
        )

    lines.extend([
        "",
        "## 5. Peak Elevation Error (cm) & Peak Timing Error (hours)",
        "",
        "| Split | Arm | Model Pixel Peak MAE cm | Harmonic Pixel Peak MAE cm | Model Pixel Timing MAE hr | Harmonic Timing MAE hr | Nearshore <40m Peak MAE cm (Model / Harm) | Nearshore <40m Timing MAE hr (Model / Harm) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in df_pk.iterrows():
        lines.append(
            f"| `{r['split']}` | `{r['arm_id']}` | {r['model_pixel_peak_mae_cm']:.2f} | {r['harm_pixel_peak_mae_cm']:.2f} | "
            f"{r['model_pixel_abs_peak_timing_mae_hr']:.2f} | {r['harm_pixel_abs_peak_timing_mae_hr']:.2f} | "
            f"{r['model_lt40m_pixel_peak_mae_cm']:.2f} / {r['harm_lt40m_pixel_peak_mae_cm']:.2f} | "
            f"{r['model_lt40m_peak_timing_mae_hr']:.2f} / {r['harm_lt40m_peak_timing_mae_hr']:.2f} |"
        )

    lines.extend([
        "",
        "## 6. Decomposed Shallow-Water Physical Equation Residuals",
        "",
        "| Split | Arm | Total PDE Loss | Mass MSE | Momentum-X MSE | Momentum-Y MSE | Smoothness MSE |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in df_pde.iterrows():
        lines.append(
            f"| `{r['split']}` | `{r['arm_id']}` | {r['pde_total_loss']:.4e} | {r['pde_mass_mse']:.4e} | "
            f"{r['pde_mom_x_mse']:.4e} | {r['pde_mom_y_mse']:.4e} | {r['pde_smoothness_mse']:.4e} |"
        )

    lines.extend([
        "",
        f"## 7. Initial-State Elevation Perturbation Sensitivity (Test Storm `{eval_manifest['peak_test_origin']['event_id']}`, `start_t = {eval_manifest['peak_test_origin']['start_t']}`, 5 seeds)",
        "",
        "| Arm | Noise SD | +1h Delta RMSE (cm) | +6h Delta RMSE (cm) | +12h Delta RMSE (cm) | +24h Delta RMSE (cm) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm in ARM_ORDER:
        for sig in (5.0, 10.0):
            vals = []
            for lh in (1, 6, 12, 24):
                row = df_sens[(df_sens['arm_id'] == arm) & (df_sens['noise_sigma_cm'] == sig) & (df_sens['lead_hr'] == lh)]
                if row.empty:
                    vals.append("—")
                else:
                    r0 = row.iloc[0]
                    vals.append(f"{r0['mean_delta_rmse_cm']:+.2f} ± {r0['sd_delta_rmse_cm']:.2f}")
            lines.append(f"| `{arm}` | {sig:.0f} cm | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## 8. GPU Memory & 24h Rollout Inference Latency (`batch_size = 1`, 288 sub-steps)",
        "",
        "| Arm | Timed Repeats | Median (s) | p95 (s) | Mean ± SD (s) | Peak Allocated VRAM (MiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in df_rt.iterrows():
        lines.append(
            f"| `{r['arm_id']}` | {int(r['timed_repeats'])} (+{int(r['warmup_repeats'])} warmup) | "
            f"{r['median_s']:.4f} | {r['p95_s']:.4f} | {r['mean_s']:.4f} ± {r['std_s']:.4f} | {r['peak_allocated_gpu_mib']:.2f} |"
        )

    # Dynamic counts & negative/mixed comparison summary for claim ledger
    n_storms = len(eval_manifest['tensor_sha256'])
    n_train = len(split['train_ids'])
    n_val = len(split['val_ids'])
    n_test = len(split['test_ids'])
    n_train_win = eval_manifest['arm_audits']['D_pinn_pushforward'].get('training_windows', 0)
    n_val_win = eval_manifest['arm_audits']['D_pinn_pushforward'].get('validation_windows', 0)

    val_24 = df_h[(df_h['split'] == 'val') & (df_h['lead_hr'] == 24)].set_index('arm_id')
    test_24 = df_h[(df_h['split'] == 'test') & (df_h['lead_hr'] == 24)].set_index('arm_id')
    best_val_arm = val_24['model_rmse_mean_cm'].idxmin()
    best_test_arm = test_24['model_rmse_mean_cm'].idxmin()
    d_val_24 = val_24.loc['D_pinn_pushforward']
    d_test_24 = test_24.loc['D_pinn_pushforward']
    rt_d = df_rt[df_rt['arm_id'] == 'D_pinn_pushforward'].iloc[0]

    # Identify exact intensity metadata for val vs test storms
    sims_by_id = {s['canonical_storm_id']: s for s in dataset_manifest.get('simulations', []) if 'canonical_storm_id' in s}
    val_sim = sims_by_id.get(split['val_ids'][0], {}) if split['val_ids'] else {}
    test_sim = sims_by_id.get(split['test_ids'][0], {}) if split['test_ids'] else {}
    train_max_swl = max((sims_by_id[gid]['peak_swl_target_t36_72_m'] for gid in split['train_ids'] if gid in sims_by_id), default=0.0)
    test_swl_ratio = (test_sim.get('peak_swl_target_t36_72_m', 0.0) / train_max_swl) if train_max_swl > 0 else float('nan')

    neg_val_harm = val_24.loc[best_val_arm, 'harmonic_rmse_mean_cm']
    neg_val_best = val_24.loc[best_val_arm, 'model_rmse_mean_cm']
    neg_test_harm = test_24.loc[best_test_arm, 'harmonic_rmse_mean_cm']
    neg_test_best = test_24.loc[best_test_arm, 'model_rmse_mean_cm']
    neg_note = (
        f"Val +24h: best neural `{best_val_arm}` (`{neg_val_best:.2f} cm`) vs Causal Harmonic (`{neg_val_harm:.2f} cm`); "
        f"Test OOD +24h: best neural `{best_test_arm}` (`{neg_test_best:.2f} cm`), `D_pinn_pushforward` (`{d_test_24['model_rmse_mean_cm']:.2f} cm`) vs Causal Harmonic (`{neg_test_harm:.2f} cm`)"
    )

    n_test_win_24h = int(df_pk[df_pk['split'] == 'test']['n_windows'].iloc[0]) if not df_pk[df_pk['split'] == 'test'].empty else 0
    lines.extend([
        "",
        "## 9. Limitations & Methodological Caveats",
        "",
        f"1. **Small Canonical Storm Sample Size:** {n_storms} operational BoB cyclones yield small held-out splits (`{n_train}` train / `{n_val}` val / `{n_test}` independent test storm). Per-window statistics (`{n_test_win_24h}` complete 24h windows/storm) reflect intra-storm evolution rather than independent storm degrees of freedom.",
        f"2. **Validation vs Out-of-Distribution Cat-5 Test Regime:** Validation `{split['val_ids']}` (`min_msl={val_sim.get('min_msl_hpa', '?')} hPa`, `peak_swl(t36..72)={val_sim.get('peak_swl_target_t36_72_m', '?')} m`) tests in-distribution cyclone intensity on an unseen macro-tidal estuary, whereas independent test `{split['test_ids']}` (`min_msl={test_sim.get('min_msl_hpa', '?')} hPa`, `max_wind={test_sim.get('max_wind_ms', '?')} m/s`, `peak_swl(t36..72)={test_sim.get('peak_swl_target_t36_72_m', '?')} m`) is an out-of-distribution Category-5 stress test (~`{test_swl_ratio:.1f}x` larger non-tidal surge residual than the training set max `{train_max_swl:.3f} m`).",
        "3. **Model-World Reference Targets:** Evaluation compares the neural surrogate against operational NOAA `STOFS-2D-Global` ADCIRC fields driven by `GFS 0.25°` atmospheric forcing (operational forecast trajectories), not sparse tide-gauge observations.",
        "4. **Regional Domain Scope:** Training and testing cover coastal Bay of Bengal (`NI` basin) patches only; cross-basin and Southern Hemisphere generalization are untested in this Phase 3/4 pilot.",
        "",
        "## 10. ETH Fellowship Claim Ledger",
        "",
        "| Proposed Claim | Measured Result | Evidence File | Cohort / Denominator | Split | Caveat |",
        "| :--- | :--- | :--- | :--- | :---: | :--- |",
        f"| Native 19ch 2x2 trained cleanly with zero fallbacks | {n_storms} strict cyclone cubes, all `19ch` native (`7,093,315` params) | `dataset_manifest.json`, `phase3_phase4_manifest.json` | {n_storms} BoB storms / {n_train_win} train & {n_val_win} val windows (`12h`) | `train/val/test` | STOFS-2D-Global + GFS 0.25° operational model world |",
        f"| Best +24h independent test CWL RMSE vs Persistence/Harmonic | `{best_test_arm}`: `{test_24.loc[best_test_arm, 'model_rmse_mean_cm']:.2f} cm` vs Persist `{test_24.loc[best_test_arm, 'persistence_rmse_mean_cm']:.2f} cm` & Harm `{test_24.loc[best_test_arm, 'harmonic_rmse_mean_cm']:.2f} cm` | `horizon_metrics_by_split.csv` | {n_test} canonical test storm / {int(test_24.loc[best_test_arm, 'n_windows'])} windows (`+24h`) | `test` | Small storm count (`N_test = {n_test}`), OOD Cat-5 intensity |",
        f"| Arm D (`D_pinn_pushforward`) +24h val & test performance | Val RMSE `{d_val_24['model_rmse_mean_cm']:.2f} cm` (SWL `{d_val_24['surge_res_model_rmse_cm']:.2f} cm`); Test RMSE `{d_test_24['model_rmse_mean_cm']:.2f} cm` (SWL `{d_test_24['surge_res_model_rmse_cm']:.2f} cm`) | `horizon_metrics_by_split.csv`, `nearshore_and_surge_residual_summary.csv` | `N_val={n_val}` ({int(d_val_24['n_windows'])} wins), `N_test={n_test}` ({int(d_test_24['n_windows'])} wins) | `val/test` | Identical seed/budget 2x2 comparison across all 4 arms |",
        f"| Negative / mixed baseline & ablation findings (reported verbatim) | {neg_note} | `horizon_metrics_by_split.csv`, `nearshore_and_surge_residual_summary.csv` | All 4 matched arms vs Causal Harmonic & Persistence | `val/test` | Pure harmonic beats neural where tide dominates or OOD wind/pressure exceeds training max |",
        f"| 24h autoregressive GPU runtime & memory footprint | Median `{rt_d['median_s']:.4f} s`, p95 `{rt_d['p95_s']:.4f} s`, `{rt_d['peak_allocated_gpu_mib']:.2f} MiB` | `runtime_gpu_benchmark.csv` | 20 CUDA-sync repeats (`288` substeps, `batch_size=1`) | `test` | Excludes file I/O and plotting; RTX 4050 Laptop GPU |",
        "",
        "## 11. Exact Reproduction Commands",
        "",
        "```bash",
        "export MPLCONFIGDIR=/tmp/stormplot PYTHONDONTWRITEBYTECODE=1",
        f"/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/ingestion/bob_cyclone_ingest.py build-grids --raw-dir ai_engine/data/bob_cyclone_raw --out-dir {tensor_dir}",
        f"/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/phase3_phase4_runner.py --tensor-dir {tensor_dir} --ckpt-root {ckpt_root}",
        f"/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/phase3_phase4_eval.py --ckpt-root {ckpt_root} --tensor-dir {tensor_dir} --output-dir {out_dir}",
        f"/home/sriman/cyclone-forecaster/venv/bin/python -m unittest discover -s ai_engine/tests -v",
        "sha256sum --check --quiet results/continuation_20261216T0943Z/SHA256SUMS",
        "```",
    ])
    return "\n".join(lines) + "\n"


def rebuild_report_from_outputs(out_dir: Path, ckpt_root: Path, tensor_dir: Path) -> Path:
    """Rebuilds phase3_phase4_report.md directly from saved CSVs and JSON manifests without rerunning GPU inference."""
    out_dir = Path(out_dir)
    eval_manifest = json.loads((out_dir / 'phase3_phase4_manifest.json').read_text())
    ds_manifest_path = out_dir / 'dataset_manifest.json'
    dataset_manifest = json.loads(ds_manifest_path.read_text()) if ds_manifest_path.exists() else {}
    report_md = _format_phase3_phase4_report(
        out_dir=out_dir,
        ckpt_root=Path(ckpt_root),
        tensor_dir=Path(tensor_dir),
        eval_manifest=eval_manifest,
        horizon_rows=pd.read_csv(out_dir / 'horizon_metrics_by_split.csv').to_dict('records'),
        nearshore_rows=pd.read_csv(out_dir / 'nearshore_and_surge_residual_summary.csv').to_dict('records'),
        peak_sum_rows=pd.read_csv(out_dir / 'peak_metrics_summary.csv').to_dict('records'),
        pde_rows=pd.read_csv(out_dir / 'pde_residuals_decomposed.csv').to_dict('records'),
        runtime_rows=pd.read_csv(out_dir / 'runtime_gpu_benchmark.csv').to_dict('records'),
        sens_rows=pd.read_csv(out_dir / 'sensitivity_4arms_summary.csv').to_dict('records'),
        dataset_manifest=dataset_manifest,
    )
    rep_path = out_dir / 'phase3_phase4_report.md'
    rep_path.write_text(report_md)
    logging.info(f"Rebuilt Phase 3 & 4 report from saved outputs -> {rep_path}")
    return rep_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt-root', type=Path, required=True)
    parser.add_argument('--tensor-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--hours', type=int, default=24)
    parser.add_argument('--first-origin', type=int, default=MIN_HISTORY_HOURS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip-cli-gate', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()

    if args.report_only:
        rebuild_report_from_outputs(args.output_dir, args.ckpt_root, args.tensor_dir)
        return

    evaluate_all_arms(
        ckpt_root=args.ckpt_root,
        tensor_dir=args.tensor_dir,
        out_dir=args.output_dir,
        hours=args.hours,
        first_origin=args.first_origin,
        seed=args.seed,
        run_cli_gate=(not args.skip_cli_gate),
    )


if __name__ == '__main__':
    main()
