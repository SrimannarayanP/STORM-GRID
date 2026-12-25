# phase1_phase2_eval.py
"""Phase 1 multi-window & harmonic-baseline evaluator, Phase 2 integrity audit, and Phase 4 metric suite."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import json
import logging
import math
import shutil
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
    build_valid_ocean_mask,
    compute_elevation_metrics_cm,
    compute_relative_rmse_reduction_pct,
    set_reproducible_seed,
    validate_hourly_timestamps,
    verify_and_load_model,
)
from config import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    IN_CHANNELS,
    MANIFEST_PATH,
    MAX_SURGE,
    MAX_VEL,
    PROCESSED_DIR,
    STD_ATM_PA,
    TRAINING_TENSORS_DIR,
    UNSTRUCTURED_DIR,
    DomainPatch,
)
from ingestion.global_catalog import GLOBAL_SEED_CATALOG, resolve_canonical_storm_group, split_by_canonical_storm_id
from ingestion.hf_archive import build_manifest
from ingestion.verify_bob_pilot_sources import verify_bob_pilot_sources
from models.surge_dataset import J2000_EPOCH, TIDAL_CONSTITUENTS, build_forcing_seq, build_static_geo_np
from models.surge_unet import RecurrentSurgeUNet
from models.harmonics import design, fit_history
from config import SUBSTEPS_PER_HOUR
from train import AutoregressivePINNLoss


DEFAULT_TIDAL_PERIODS_HR = tuple(p for p, _ in TIDAL_CONSTITUENTS)  # M2, S2, K1, O1


def fit_predict_causal_harmonic_tide(
    times_hist: np.ndarray,
    h_hist: np.ndarray,
    times_fut: np.ndarray,
    ocean_mask: np.ndarray,
    periods_hr: tuple[float, ...] = DEFAULT_TIDAL_PERIODS_HR,
    min_history_hrs: float = 36.0,
    max_cond: float = 50.0,
) -> dict:
    """
    Causal harmonic tidal baseline: fits mean + harmonic constituents (M2, S2, K1, O1) via OLS
    using ONLY causal history (times_hist, h_hist) at or before forecast origin t0.
    Skips origins with elapsed history < min_history_hrs or ill-conditioned design matrices.
    """
    t_hist_dt = pd.to_datetime(times_hist).to_numpy(dtype='datetime64[ns]')
    t_fut_dt = pd.to_datetime(times_fut).to_numpy(dtype='datetime64[ns]')
    if not len(t_hist_dt):
        return dict(status='SKIPPED_INSUFFICIENT_HISTORY', pred_h=None, n_hist_steps=0,
                    history_hrs=0., cond=float('inf'))
    hours = (t_hist_dt-t_hist_dt[-1])/np.timedelta64(1,'h')
    future = (t_fut_dt-t_hist_dt[-1])/np.timedelta64(1,'h')
    if not np.isfinite(future).all() or np.any(future <= 0):
        raise ValueError('Forecast timestamps must follow the history')
    info, beta = fit_history(hours, h_hist, ocean_mask, min_history_hrs, max_cond, periods_hr)
    pred = None
    if beta is not None:
        pred = np.tensordot(design(future, periods_hr), beta, axes=1).astype(np.float32)
    return dict(info, pred_h=pred)


def compute_empirical_tidal_phase(h_raw: np.ndarray, topo_raw: np.ndarray) -> pd.DataFrame:
    """
    Computes domain-mean ocean elevation, hourly time derivative, quadrature tidal phase angle [-pi, pi),
    4 tidal quadrant labels (High_Slack, Falling_Ebb, Low_Slack, Rising_Flood), and 8 phase bins.
    """
    static_ocean = np.isfinite(topo_raw) & (topo_raw < 0.0)
    mean_elev_m = np.nanmean(h_raw[:, static_ocean], axis=1).astype(np.float64)
    d_elev_dt = np.gradient(mean_elev_m, 1.0)
    anom = mean_elev_m - np.mean(mean_elev_m)
    omega_m2 = 2.0 * math.pi / 12.4206012
    phi_rad = np.arctan2(-d_elev_dt / omega_m2, anom)
    phi_deg = np.rad2deg(phi_rad)  # [-180, 180]

    quadrants = []
    for p in phi_rad:
        ap = abs(p)
        if ap <= 0.25 * math.pi:
            quadrants.append('High_Slack')
        elif p > 0.25 * math.pi and p < 0.75 * math.pi:
            quadrants.append('Falling_Ebb')
        elif ap >= 0.75 * math.pi:
            quadrants.append('Low_Slack')
        else:
            quadrants.append('Rising_Flood')

    bins_8 = np.floor(((phi_deg + 180.0) % 360.0) / 45.0).astype(int)
    return pd.DataFrame({
        't_idx': np.arange(len(mean_elev_m), dtype=int),
        'domain_mean_elev_m': mean_elev_m,
        'domain_d_elev_dt_m_hr': d_elev_dt,
        'tidal_phase_rad': phi_rad,
        'tidal_phase_deg': phi_deg,
        'tidal_quadrant': quadrants,
        'tidal_bin8': bins_8,
    })


def compute_window_peak_metrics(
    pred_seq_m: np.ndarray,
    ref_seq_m: np.ndarray,
    pers_seq_m: np.ndarray,
    valid_window_mask: np.ndarray,
    harm_seq_m: np.ndarray | None = None,
) -> dict:
    """Computes Phase 4 24h peak elevation error (cm) and peak timing error (hours)."""
    pred_w = pred_seq_m[:, valid_window_mask].astype(np.float64)
    ref_w = ref_seq_m[:, valid_window_mask].astype(np.float64)
    pers_w = pers_seq_m[:, valid_window_mask].astype(np.float64)

    ref_dom_peak_cm = float(np.max(ref_w) * 100.0)
    pred_dom_peak_cm = float(np.max(pred_w) * 100.0)
    pers_dom_peak_cm = float(np.max(pers_w) * 100.0)

    ref_pix_peak = np.max(ref_w, axis=0)
    pred_pix_peak = np.max(pred_w, axis=0)
    pers_pix_peak = np.max(pers_w, axis=0)

    ref_dom_mean_t = np.mean(ref_w, axis=1)
    pred_dom_mean_t = np.mean(pred_w, axis=1)
    ref_peak_hr = int(np.argmax(ref_dom_mean_t)) + 1
    pred_peak_hr = int(np.argmax(pred_dom_mean_t)) + 1

    ref_pix_peak_hr = np.argmax(ref_w, axis=0) + 1
    pred_pix_peak_hr = np.argmax(pred_w, axis=0) + 1

    out = {
        'ref_domain_peak_cm': ref_dom_peak_cm,
        'model_domain_peak_err_cm': pred_dom_peak_cm - ref_dom_peak_cm,
        'pers_domain_peak_err_cm': pers_dom_peak_cm - ref_dom_peak_cm,
        'model_pixel_peak_mae_cm': float(np.mean(np.abs(pred_pix_peak - ref_pix_peak) * 100.0)),
        'pers_pixel_peak_mae_cm': float(np.mean(np.abs(pers_pix_peak - ref_pix_peak) * 100.0)),
        'ref_domain_mean_peak_hr': ref_peak_hr,
        'model_domain_peak_timing_err_hr': int(pred_peak_hr - ref_peak_hr),
        'model_pixel_abs_peak_timing_mae_hr': float(np.mean(np.abs(pred_pix_peak_hr - ref_pix_peak_hr))),
        'model_pixel_abs_peak_timing_median_hr': float(np.median(np.abs(pred_pix_peak_hr - ref_pix_peak_hr))),
    }

    if harm_seq_m is not None:
        harm_w = harm_seq_m[:, valid_window_mask].astype(np.float64)
        harm_dom_peak_cm = float(np.max(harm_w) * 100.0)
        harm_pix_peak = np.max(harm_w, axis=0)
        harm_peak_hr = int(np.argmax(np.mean(harm_w, axis=1))) + 1
        harm_pix_peak_hr = np.argmax(harm_w, axis=0) + 1
        out.update({
            'harmonic_domain_peak_err_cm': harm_dom_peak_cm - ref_dom_peak_cm,
            'harmonic_pixel_peak_mae_cm': float(np.mean(np.abs(harm_pix_peak - ref_pix_peak) * 100.0)),
            'harmonic_domain_peak_timing_err_hr': int(harm_peak_hr - ref_peak_hr),
            'harmonic_pixel_abs_peak_timing_mae_hr': float(np.mean(np.abs(harm_pix_peak_hr - ref_pix_peak_hr))),
        })
    else:
        out.update({
            'harmonic_domain_peak_err_cm': float('nan'),
            'harmonic_pixel_peak_mae_cm': float('nan'),
            'harmonic_domain_peak_timing_err_hr': float('nan'),
            'harmonic_pixel_abs_peak_timing_mae_hr': float('nan'),
        })

    return out


def run_all_windows_evaluation(
    nc_path: Path,
    model: RecurrentSurgeUNet,
    device: torch.device,
    hours: int = 24,
    sub_steps_per_hr: int = SUBSTEPS_PER_HOUR,
    harmonic_min_history_hrs: float = 36.0,
    seed: int = 42,
) -> dict:
    """
    Evaluates all eligible complete 24h starting windows in nc_path with paired Persistence,
    Causal Harmonic Tidal Baseline, Nearshore metrics, and Shallow-Water PDE residuals.
    """
    if sub_steps_per_hr != SUBSTEPS_PER_HOUR:
        raise ValueError('Inference timestep mismatch')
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

    # Check uniform hourly timestamps across entire file
    full_ts_audit = validate_hourly_timestamps(times_raw, start_t=0, requested_hrs=n_total - 1)
    if full_ts_audit['has_timestamp_discontinuity']:
        raise ValueError(f"Non-hourly timestamp gap detected in {nc_path.name} at step {full_ts_audit['discontinuity_step']}.")

    max_start_t = n_total - 1 - hours
    eligible_starts = list(range(0, max_start_t + 1))
    excluded_starts = list(range(max_start_t + 1, n_total))

    phase_df = compute_empirical_tidal_phase(h_raw, topo_raw)
    static_ocean = np.isfinite(topo_raw) & (topo_raw < 0.0)
    shelf_40_mask_base = static_ocean & (topo_raw > -40.0)
    shelf_10_mask_base = static_ocean & (topo_raw > -10.0)

    has_surge_residual_var = ('surge_residual_h' in cube['attrs'])  # placeholder False unless dataset var exists
    with xr.open_dataset(nc_path, engine='h5netcdf') as ds_chk:
        has_surge_residual_var = ('surge_residual_h' in ds_chk.data_vars)

    # Stage tensors on GPU once for fast deterministic window evaluation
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
    pinn_criterion = AutoregressivePINNLoss(dt=3600.0 / sub_steps_per_hr, dry_tolerance=DRY_TOLERANCE_M).to(device)

    model.eval()
    all_window_rows = []
    peak_rows = []
    skipped_harmonic = []

    t_eval_start = time.perf_counter()
    for st in eligible_starts:
        # Causal harmonic fit strictly on [0 .. st]
        harm_res = fit_predict_causal_harmonic_tide(
            times_hist=times_raw[:st + 1],
            h_hist=h_raw[:st + 1],
            times_fut=times_raw[st + 1:st + 1 + hours],
            ocean_mask=static_ocean,
            min_history_hrs=harmonic_min_history_hrs,
        )
        harm_seq_m = harm_res['pred_h']
        if harm_seq_m is None:
            skipped_harmonic.append({
                'start_t': int(st),
                'status': harm_res['status'],
                'history_hrs': harm_res['history_hrs'],
                'cond': harm_res['cond'],
            })

        curr_fluid_scaled = (fluid_all_t[st:st + 1] / scale_fluid).clone()
        hidden_state = None
        h0_ref = h_raw[st]
        init_time_utc = pd.Timestamp(times_raw[st]).strftime('%Y-%m-%dT%H:%M:%SZ')

        pred_seq_m = np.empty((hours, topo_raw.shape[0], topo_raw.shape[1]), dtype=np.float32)
        window_valid_all = static_ocean.copy()

        with torch.inference_mode():
            for lead_h in range(1, hours + 1):
                t0_idx = st + lead_h - 1
                t1_idx = st + lead_h
                forcing_seq = build_forcing_seq(
                    static_geo_t,
                    meteo_all_t[t0_idx:t0_idx + 1],
                    meteo_all_t[t1_idx:t1_idx + 1],
                    t_hrs_t[t0_idx:t0_idx + 1],
                    sub_steps_per_hr,
                )
                pred_seq_scaled, hidden_state = model(forcing_seq, curr_fluid_scaled, hidden_state=hidden_state, return_hidden=True)

                # Physical Shallow-Water PDE residual mean over the 12 micro-steps of hour lead_h
                pde_acc = 0.0
                prev_sub = curr_fluid_scaled
                for sub_i in range(sub_steps_per_hr):
                    nxt_sub = pred_seq_scaled[:, sub_i]
                    pde_acc += float(pinn_criterion.compute_pde_loss(nxt_sub, prev_sub, forcing_seq[:, sub_i], dx_t, dy_t).item())
                    prev_sub = nxt_sub
                mean_pde_res = pde_acc / sub_steps_per_hr

                curr_fluid_scaled = pred_seq_scaled[:, -1]
                pred_h_m = (curr_fluid_scaled[0, 0].detach().cpu().numpy() * MAX_SURGE).astype(np.float32)
                pred_seq_m[lead_h - 1] = pred_h_m

                ref_h_m = h_raw[t1_idx]
                valid_mask, mask_counts = build_valid_ocean_mask(topo_raw, h0_ref, ref_h_m, dry_tolerance_m=DRY_TOLERANCE_M)
                window_valid_all &= valid_mask

                m_all = compute_elevation_metrics_cm(pred_h_m, ref_h_m, valid_mask)
                p_all = compute_elevation_metrics_cm(h0_ref, ref_h_m, valid_mask)

                m40_mask = valid_mask & shelf_40_mask_base
                m10_mask = valid_mask & shelf_10_mask_base
                m_40 = compute_elevation_metrics_cm(pred_h_m, ref_h_m, m40_mask)
                p_40 = compute_elevation_metrics_cm(h0_ref, ref_h_m, m40_mask)
                m_10 = compute_elevation_metrics_cm(pred_h_m, ref_h_m, m10_mask)
                p_10 = compute_elevation_metrics_cm(h0_ref, ref_h_m, m10_mask)

                if harm_seq_m is not None:
                    hm_h = harm_seq_m[lead_h - 1]
                    h_all = compute_elevation_metrics_cm(hm_h, ref_h_m, valid_mask)
                    h_40 = compute_elevation_metrics_cm(hm_h, ref_h_m, m40_mask)
                    h_10 = compute_elevation_metrics_cm(hm_h, ref_h_m, m10_mask)
                    h_rmse, h_mae, h_bias = h_all['rmse_cm'], h_all['mae_cm'], h_all['bias_cm']
                    h_40_rmse, h_10_rmse = h_40['rmse_cm'], h_10['rmse_cm']
                else:
                    h_rmse = h_mae = h_bias = h_40_rmse = h_10_rmse = float('nan')

                orig_ph = phase_df.iloc[st]
                tgt_ph = phase_df.iloc[t1_idx]

                all_window_rows.append({
                    'start_t': int(st),
                    'lead_hr': int(lead_h),
                    't_target': int(t1_idx),
                    'init_time_utc': init_time_utc,
                    'valid_time_utc': pd.Timestamp(times_raw[t1_idx]).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'origin_tidal_quadrant': orig_ph['tidal_quadrant'],
                    'origin_tidal_phase_deg': float(orig_ph['tidal_phase_deg']),
                    'target_tidal_quadrant': tgt_ph['tidal_quadrant'],
                    'target_tidal_phase_deg': float(tgt_ph['tidal_phase_deg']),
                    'target_tidal_bin8': int(tgt_ph['tidal_bin8']),
                    'valid_ocean_cells': mask_counts['valid_ocean_cells'],
                    'excluded_ocean_cells': mask_counts['excluded_total_ocean_cells'],
                    'model_rmse_cm': m_all['rmse_cm'],
                    'model_mae_cm': m_all['mae_cm'],
                    'model_bias_cm': m_all['bias_cm'],
                    'persistence_rmse_cm': p_all['rmse_cm'],
                    'persistence_mae_cm': p_all['mae_cm'],
                    'persistence_bias_cm': p_all['bias_cm'],
                    'harmonic_eligible': harm_seq_m is not None,
                    'harmonic_status': harm_res['status'],
                    'harmonic_rmse_cm': h_rmse,
                    'harmonic_mae_cm': h_mae,
                    'harmonic_bias_cm': h_bias,
                    'model_nearshore_lt40m_rmse_cm': m_40['rmse_cm'],
                    'pers_nearshore_lt40m_rmse_cm': p_40['rmse_cm'],
                    'harm_nearshore_lt40m_rmse_cm': h_40_rmse,
                    'model_nearshore_lt10m_rmse_cm': m_10['rmse_cm'],
                    'pers_nearshore_lt10m_rmse_cm': p_10['rmse_cm'],
                    'harm_nearshore_lt10m_rmse_cm': h_10_rmse,
                    'pde_residual_mean': mean_pde_res,
                    'surge_residual_err_status': 'AVAILABLE' if has_surge_residual_var else 'UNAVAILABLE_NO_SEPARATE_ADCIRC_TIDE_FIELD',
                })

        pers_seq_m = np.broadcast_to(h0_ref[None, :, :], pred_seq_m.shape)
        ref_seq_m = h_raw[st + 1:st + 1 + hours]
        pk = compute_window_peak_metrics(pred_seq_m, ref_seq_m, pers_seq_m, window_valid_all, harm_seq_m=harm_seq_m)
        pk['start_t'] = int(st)
        pk['init_time_utc'] = init_time_utc
        pk['origin_tidal_quadrant'] = phase_df.iloc[st]['tidal_quadrant']
        pk['harmonic_eligible'] = harm_seq_m is not None
        peak_rows.append(pk)

        if (st + 1) % 30 == 0 or st == eligible_starts[-1]:
            logging.info(f"[All-Window Phase 1] Completed start_t={st} ({st + 1}/{len(eligible_starts)}) in {time.perf_counter() - t_eval_start:.1f}s")

    return {
        'window_rows': all_window_rows,
        'peak_rows': peak_rows,
        'phase_df': phase_df,
        'eligible_starts': eligible_starts,
        'excluded_shortened_starts': excluded_starts,
        'skipped_harmonic': skipped_harmonic,
        'elapsed_s': float(time.perf_counter() - t_eval_start),
    }


def summarize_horizon_distributions(window_rows: list[dict]) -> list[dict]:
    """Computes mean, median, p95, and worst-case (max) RMSE and MAE at every lead hour across cohorts."""
    df = pd.DataFrame(window_rows)
    out = []

    cohorts = [
        ('all_eligible_24h_windows', df, ('model', 'persistence')),
        ('harmonic_eligible_windows', df[df['harmonic_eligible']], ('model', 'persistence', 'harmonic')),
    ]

    for cohort_name, cdf, methods in cohorts:
        if cdf.empty:
            continue
        for lead_h, grp in cdf.groupby('lead_hr'):
            row = {
                'cohort': cohort_name,
                'lead_hr': int(lead_h),
                'n_windows': int(len(grp)),
            }
            for m_name in methods:
                rmse_col = f'{m_name}_rmse_cm'
                mae_col = f'{m_name}_mae_cm'
                bias_col = f'{m_name}_bias_cm'
                vals_r = grp[rmse_col].to_numpy(dtype=np.float64)
                vals_m = grp[mae_col].to_numpy(dtype=np.float64)
                vals_b = grp[bias_col].to_numpy(dtype=np.float64)
                worst_idx = int(grp[rmse_col].idxmax())
                row.update({
                    f'{m_name}_rmse_mean_cm': float(np.mean(vals_r)),
                    f'{m_name}_rmse_median_cm': float(np.median(vals_r)),
                    f'{m_name}_rmse_p95_cm': float(np.percentile(vals_r, 95)),
                    f'{m_name}_rmse_worst_cm': float(np.max(vals_r)),
                    f'{m_name}_rmse_worst_start_t': int(grp.loc[worst_idx, 'start_t']),
                    f'{m_name}_mae_mean_cm': float(np.mean(vals_m)),
                    f'{m_name}_mae_median_cm': float(np.median(vals_m)),
                    f'{m_name}_mae_p95_cm': float(np.percentile(vals_m, 95)),
                    f'{m_name}_mae_worst_cm': float(np.max(vals_m)),
                    f'{m_name}_bias_mean_cm': float(np.mean(vals_b)),
                    f'{m_name}_bias_median_cm': float(np.median(vals_b)),
                })
            if 'harmonic' not in methods:
                for k in ('rmse_mean_cm', 'rmse_median_cm', 'rmse_p95_cm', 'rmse_worst_cm', 'rmse_worst_start_t', 'mae_mean_cm', 'mae_median_cm', 'mae_p95_cm', 'mae_worst_cm', 'bias_mean_cm', 'bias_median_cm'):
                    row[f'harmonic_{k}'] = float('nan')

            # Nearshore and PDE means
            row['model_nearshore_lt40m_rmse_mean_cm'] = float(grp['model_nearshore_lt40m_rmse_cm'].mean())
            row['pers_nearshore_lt40m_rmse_mean_cm'] = float(grp['pers_nearshore_lt40m_rmse_cm'].mean())
            row['harm_nearshore_lt40m_rmse_mean_cm'] = float(grp['harm_nearshore_lt40m_rmse_cm'].mean()) if 'harmonic' in methods else float('nan')
            row['model_nearshore_lt10m_rmse_mean_cm'] = float(grp['model_nearshore_lt10m_rmse_cm'].mean())
            row['pde_residual_mean'] = float(grp['pde_residual_mean'].mean())
            out.append(row)

    return out


def analyze_tidal_phase_and_drift(window_rows: list[dict]) -> tuple[list[dict], dict]:
    """
    Analyzes error by tidal phase and performs controlled fixed-target drift-vs-periodicity
    and two-way variance decomposition across all leads.
    """
    df = pd.DataFrame(window_rows)
    df['phase_delta_deg'] = ((df['target_tidal_phase_deg'] - df['origin_tidal_phase_deg'] + 180.0) % 360.0) - 180.0

    # 1. Tidal phase summary (target quadrant, origin quadrant, and target_quadrant x key leads)
    phase_rows = []
    for axis_name, col in (('target_tidal_quadrant', 'target_tidal_quadrant'), ('origin_tidal_quadrant', 'origin_tidal_quadrant')):
        for q_val, grp in df.groupby(col):
            phase_rows.append({
                'grouping': axis_name,
                'phase_label': q_val,
                'lead_hr': 'all_1_to_24',
                'n_samples': int(len(grp)),
                'model_rmse_mean_cm': float(grp['model_rmse_cm'].mean()),
                'model_rmse_median_cm': float(grp['model_rmse_cm'].median()),
                'model_rmse_p95_cm': float(np.percentile(grp['model_rmse_cm'], 95)),
                'model_rmse_worst_cm': float(grp['model_rmse_cm'].max()),
                'model_bias_mean_cm': float(grp['model_bias_cm'].mean()),
                'persistence_rmse_mean_cm': float(grp['persistence_rmse_cm'].mean()),
                'harmonic_rmse_mean_cm': float(grp['harmonic_rmse_cm'].mean()),
            })

    for (q_val, lh), grp in df[df['lead_hr'].isin([1, 6, 12, 24])].groupby(['target_tidal_quadrant', 'lead_hr']):
        phase_rows.append({
            'grouping': 'target_quadrant_x_lead',
            'phase_label': q_val,
            'lead_hr': int(lh),
            'n_samples': int(len(grp)),
            'model_rmse_mean_cm': float(grp['model_rmse_cm'].mean()),
            'model_rmse_median_cm': float(grp['model_rmse_cm'].median()),
            'model_rmse_p95_cm': float(np.percentile(grp['model_rmse_cm'], 95)),
            'model_rmse_worst_cm': float(grp['model_rmse_cm'].max()),
            'model_bias_mean_cm': float(grp['model_bias_cm'].mean()),
            'persistence_rmse_mean_cm': float(grp['persistence_rmse_cm'].mean()),
            'harmonic_rmse_mean_cm': float(grp['harmonic_rmse_cm'].mean()),
        })

    # 2. Drift vs Periodicity Decomposition
    def _fit_drift_and_harmonics(leads: np.ndarray, y_cm: np.ndarray) -> dict:
        w_m2 = 2.0 * math.pi / 12.4206012
        w_k1 = 2.0 * math.pi / 23.9344696
        x_mat = np.column_stack([
            np.ones_like(leads),
            leads,
            np.cos(w_m2 * leads), np.sin(w_m2 * leads),
            np.cos(w_k1 * leads), np.sin(w_k1 * leads),
        ])
        beta, _, _, _ = np.linalg.lstsq(x_mat, y_cm, rcond=None)
        y_hat = x_mat @ beta
        ss_tot = float(np.sum((y_cm - np.mean(y_cm)) ** 2))
        ss_res = float(np.sum((y_cm - y_hat) ** 2))
        return {
            'intercept_cm': float(beta[0]),
            'linear_drift_slope_cm_per_hr': float(beta[1]),
            'm2_periodic_amp_cm': float(math.hypot(beta[2], beta[3])),
            'k1_periodic_amp_cm': float(math.hypot(beta[4], beta[5])),
            'fit_r2': float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0,
        }

    # A) Phase-averaged across all 162 origins
    lead_curve_162 = df.groupby('lead_hr', as_index=False)[['model_rmse_cm', 'persistence_rmse_cm']].mean().sort_values('lead_hr')
    leads_arr = lead_curve_162['lead_hr'].to_numpy(dtype=np.float64)

    # Only targets having one saved row at every lead are comparable.
    def fixed(rows, metrics):
        if rows.duplicated(['lead_hr', 't_target']).any():
            raise ValueError('Duplicate lead/target pairs')
        targets = sorted(set.intersection(*(set(rows.loc[rows.lead_hr == h, 't_target']) for h in leads_arr)))
        if not targets:
            raise ValueError('No targets common to every lead')
        subset = rows[rows.t_target.isin(targets)]
        if not np.isfinite(subset[metrics].values).all():
            raise ValueError('Nonfinite fixed-target scores')
        return targets, subset.groupby('lead_hr', as_index=False)[metrics].mean()

    targets, fixed_curve = fixed(df, ['model_rmse_cm', 'persistence_rmse_cm', 'model_mae_cm'])
    paired_targets, paired_curve = fixed(df[df.harmonic_eligible],
                                        ['model_rmse_cm', 'persistence_rmse_cm', 'harmonic_rmse_cm'])

    # D) Variance explained (eta^2) by lead_hr vs target_tidal_bin8 vs phase_delta_bin
    df['phase_delta_bin8'] = np.floor(((df['phase_delta_deg'] + 180.0) % 360.0) / 45.0).astype(int)

    def _eta_sq(sub_df: pd.DataFrame, target_col: str, group_col: str) -> float:
        y = sub_df[target_col].to_numpy(dtype=np.float64)
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot <= 0.0:
            return 0.0
        grp_means = sub_df.groupby(group_col)[target_col].transform('mean').to_numpy(dtype=np.float64)
        ss_between = float(np.sum((grp_means - np.mean(y)) ** 2))
        return float(ss_between / ss_tot)

    df_harm = df[df['harmonic_eligible']]
    variance_eta2 = {
        'model_rmse_eta2': {
            'by_lead_hr': _eta_sq(df, 'model_rmse_cm', 'lead_hr'),
            'by_target_tidal_bin8': _eta_sq(df, 'model_rmse_cm', 'target_tidal_bin8'),
            'by_origin_tidal_quadrant': _eta_sq(df, 'model_rmse_cm', 'origin_tidal_quadrant'),
            'by_phase_delta_bin8': _eta_sq(df, 'model_rmse_cm', 'phase_delta_bin8'),
        },
        'persistence_rmse_eta2': {
            'by_lead_hr': _eta_sq(df, 'persistence_rmse_cm', 'lead_hr'),
            'by_target_tidal_bin8': _eta_sq(df, 'persistence_rmse_cm', 'target_tidal_bin8'),
            'by_phase_delta_bin8': _eta_sq(df, 'persistence_rmse_cm', 'phase_delta_bin8'),
        },
        'harmonic_rmse_eta2': {
            'by_lead_hr': _eta_sq(df_harm, 'harmonic_rmse_cm', 'lead_hr'),
            'by_target_tidal_bin8': _eta_sq(df_harm, 'harmonic_rmse_cm', 'target_tidal_bin8'),
            'by_phase_delta_bin8': _eta_sq(df_harm, 'harmonic_rmse_cm', 'phase_delta_bin8'),
        },
    }

    analysis = {
        'n_eligible_24h_windows': int(df['start_t'].nunique()),
        'n_harmonic_eligible_windows': int(df_harm['start_t'].nunique()),
        'phase_averaged_162_fit': {
            'model_rmse': _fit_drift_and_harmonics(leads_arr, lead_curve_162['model_rmse_cm'].to_numpy(dtype=np.float64)),
            'persistence_rmse': _fit_drift_and_harmonics(leads_arr, lead_curve_162['persistence_rmse_cm'].to_numpy(dtype=np.float64)),
        },
        'common_targets': targets,
        'common_paired_targets': paired_targets,
        'fixed_target_curve': fixed_curve.to_dict(orient='records'),
        'fixed_target_fit': {
            'model_rmse': _fit_drift_and_harmonics(fixed_curve['lead_hr'].to_numpy(dtype=np.float64), fixed_curve['model_rmse_cm'].to_numpy(dtype=np.float64)),
            'persistence_rmse': _fit_drift_and_harmonics(fixed_curve['lead_hr'].to_numpy(dtype=np.float64), fixed_curve['persistence_rmse_cm'].to_numpy(dtype=np.float64)),
        },
        'fixed_target_3way_curve': paired_curve.to_dict(orient='records'),
        'variance_explained_eta2': variance_eta2,
    }
    return phase_rows, analysis


def _save_phase1_figures(
    dist_rows: list[dict],
    window_rows: list[dict],
    drift_analysis: dict,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    df_dist = pd.DataFrame(dist_rows)
    df_win = pd.DataFrame(window_rows)

    # Figure 1: 3-Way Horizon Distributions (Mean, Median, P95, Worst-case)
    sub_h = df_dist[df_dist['cohort'] == 'harmonic_eligible_windows'].sort_values('lead_hr')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)

    for ax, metric_tag, ttl in (
        (axes[0], 'rmse', 'RMSE Distribution by Lead (N=126 Harmonic-Eligible Windows)'),
        (axes[1], 'mae', 'MAE Distribution by Lead (N=126 Harmonic-Eligible Windows)'),
    ):
        for m_name, lbl, col in (
            ('model', 'Adapted Model (14ch->19ch)', '#1f77b4'),
            ('persistence', 'Persistence', '#d62728'),
            ('harmonic', 'Causal 4-Const Harmonic OLS', '#2ca02c'),
        ):
            leads = sub_h['lead_hr']
            ax.plot(leads, sub_h[f'{m_name}_{metric_tag}_mean_cm'], label=f'{lbl} (Mean)', color=col, linewidth=2.0)
            ax.plot(leads, sub_h[f'{m_name}_{metric_tag}_median_cm'], color=col, linestyle='--', linewidth=1.2, alpha=0.8)
            ax.fill_between(
                leads,
                sub_h[f'{m_name}_{metric_tag}_median_cm'],
                sub_h[f'{m_name}_{metric_tag}_p95_cm'],
                color=col,
                alpha=0.14,
                label=f'{lbl} (Median-P95)',
            )
            ax.plot(leads, sub_h[f'{m_name}_{metric_tag}_worst_cm'], color=col, linestyle=':', linewidth=1.1, alpha=0.7)
        ax.set_xlabel('Lead Time (hours)')
        ax.set_ylabel(f'{metric_tag.upper()} (cm)')
        ax.set_title(ttl)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='upper left')

    fig.savefig(fig_dir / 'horizon_distributions_3way.png', dpi=200)
    plt.close(fig)

    # Figure 2: Error by Tidal Phase & Forecast Lead Time
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    quad_order = ['High_Slack', 'Falling_Ebb', 'Low_Slack', 'Rising_Flood']
    piv_mod = df_win.pivot_table(index='target_tidal_quadrant', columns='lead_hr', values='model_rmse_cm', aggfunc='mean').reindex(quad_order)
    im0 = axes[0].imshow(piv_mod.values, aspect='auto', cmap='viridis')
    axes[0].set_yticks(range(len(quad_order)))
    axes[0].set_yticklabels(quad_order)
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set_xticklabels([f'+{h}h' for h in range(1, 25, 3)])
    axes[0].set_xlabel('Forecast Lead Time')
    axes[0].set_title('Model Mean RMSE (cm) by Target Tidal Phase & Lead (N=162)')
    plt.colorbar(im0, ax=axes[0], label='RMSE (cm)')

    df_harm = df_win[df_win['harmonic_eligible']]
    for m_name, lbl, col in (
        ('model_rmse_cm', 'Model (N=162)', '#1f77b4'),
        ('persistence_rmse_cm', 'Persistence (N=162)', '#d62728'),
        ('harmonic_rmse_cm', 'Causal Harmonic (N=126)', '#2ca02c'),
    ):
        src = df_harm if m_name == 'harmonic_rmse_cm' else df_win
        grp = src.groupby('target_tidal_quadrant')[m_name].agg(mean='mean', p95=lambda s: np.percentile(s, 95)).reindex(quad_order)
        axes[1].plot(quad_order, grp['mean'], marker='o', linewidth=2.0, color=col, label=f'{lbl} Mean')
        axes[1].plot(quad_order, grp['p95'], marker='^', linestyle='--', linewidth=1.2, color=col, alpha=0.7, label=f'{lbl} P95')

    axes[1].set_ylabel('RMSE (cm)')
    axes[1].set_title('Error Across Target Tidal Quadrants (Pooled Leads +1..+24h)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.savefig(fig_dir / 'error_by_tidal_phase_and_lead.png', dpi=200)
    plt.close(fig)

    # Figure 3: Drift vs Periodicity Decomposition (Fixed-Target Controlled Curve + Eta^2)
    fixed_all = pd.DataFrame(drift_analysis['fixed_target_curve'])
    fixed_three = pd.DataFrame(drift_analysis['fixed_target_3way_curve'])
    eta2 = drift_analysis['variance_explained_eta2']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)

    axes[0].plot(fixed_all['lead_hr'], fixed_all['model_rmse_cm'], marker='o', linewidth=2.2, color='#1f77b4', label=f"Model (N={len(drift_analysis['common_targets'])})" )
    axes[0].plot(fixed_all['lead_hr'], fixed_all['persistence_rmse_cm'], linestyle='--', linewidth=1.8, color='#d62728', label=f"Persistence (N={len(drift_analysis['common_targets'])})" )
    axes[0].plot(fixed_three['lead_hr'], fixed_three['harmonic_rmse_cm'], marker='s', markersize=4, linewidth=1.8, color='#2ca02c', label=f"Harmonic (N={len(drift_analysis['common_paired_targets'])})" )
    axes[0].set_xlabel('Lead Time (hours)')
    axes[0].set_ylabel('Mean RMSE (cm)')
    axes[0].set_title('Common target times across leads, masks may vary')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    factors = ['Lead Time\n(lead_hr)', 'Target Tidal Phase\n(8 bins)', 'Phase Delta\n(target - origin)']
    x_pos = np.arange(len(factors))
    w_bar = 0.25
    m_vals = [eta2['model_rmse_eta2']['by_lead_hr'], eta2['model_rmse_eta2']['by_target_tidal_bin8'], eta2['model_rmse_eta2']['by_phase_delta_bin8']]
    p_vals = [eta2['persistence_rmse_eta2']['by_lead_hr'], eta2['persistence_rmse_eta2']['by_target_tidal_bin8'], eta2['persistence_rmse_eta2']['by_phase_delta_bin8']]
    h_vals = [eta2['harmonic_rmse_eta2']['by_lead_hr'], eta2['harmonic_rmse_eta2']['by_target_tidal_bin8'], eta2['harmonic_rmse_eta2']['by_phase_delta_bin8']]

    axes[1].bar(x_pos - w_bar, [100 * v for v in m_vals], width=w_bar, color='#1f77b4', label='Adapted Model')
    axes[1].bar(x_pos, [100 * v for v in p_vals], width=w_bar, color='#d62728', label='Persistence')
    axes[1].bar(x_pos + w_bar, [100 * v for v in h_vals], width=w_bar, color='#2ca02c', label='Causal Harmonic')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(factors)
    axes[1].set_ylabel('Variance Explained (% of Total SS)')
    axes[1].set_title('One-Factor Variance Decomposition Across All Windows')
    axes[1].grid(True, axis='y', alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.savefig(fig_dir / 'drift_vs_periodicity_decomposition.png', dpi=200)
    plt.close(fig)


def _format_phase1_phase2_report(
    out_dir: Path,
    env_info: dict,
    ckpt_audit: dict,
    ckpt_load: dict,
    eval_res: dict,
    dist_rows: list[dict],
    peak_rows: list[dict],
    drift_analysis: dict,
    dataset_manifest: dict,
    bob_pilot: dict,
    cmds: dict,
) -> str:
    df_dist = pd.DataFrame(dist_rows)
    df_all = df_dist[df_dist['cohort'] == 'all_eligible_24h_windows'].set_index('lead_hr')
    df_harm = df_dist[df_dist['cohort'] == 'harmonic_eligible_windows'].set_index('lead_hr')
    df_peak = pd.DataFrame(peak_rows)

    fixed_fit = drift_analysis['fixed_target_fit']['model_rmse']
    pa162_fit = drift_analysis['phase_averaged_162_fit']['model_rmse']
    eta2 = drift_analysis['variance_explained_eta2']
    sim_meta = dataset_manifest['simulations']['20230112']

    lines = [
        "# STORM-GRID Phase 1 Multi-Window Evaluation & Phase 2 Data-Integrity Audit",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Git Commit:** `{env_info['git_head_commit']}` (`{env_info['git_remote_origin']}`)",
        f"- **Hardware:** `{env_info['hardware'].get('device_name', 'CPU')}` | Python `{env_info['python_version']}` | PyTorch `{env_info['pytorch_version']}`",
        f"- **Checkpoint Evaluated:** `{ckpt_audit['name']}` (SHA-256 `{ckpt_audit['sha256']}`, mode `{ckpt_load['weight_mode']}`, `{ckpt_load['untrained_zero_padded_params']}` zero-padded weights)",
        f"- **Subject Dataset:** `structured_surge_20230112.nc` — **`{sim_meta['event_type']}`** (`{sim_meta['catalog_event_id']}`), NOT a cyclone surge event. In-sample exploratory hindcast only.",
        "",
        "## Phase 1 — Multi-Window Evaluation Across All 162 Eligible 24h Windows",
        "",
        f"- **Window Coverage:** `186` hourly steps (`2023-01-11T19:00Z` to `2023-01-19T12:00Z`) yield **`{len(eval_res['eligible_starts'])}` complete 24h windows** (`start_t = 0..161`), with `24` trailing indices (`162..185`) excluded as `<24h` shortened tails.",
        f"- The four-constituent fit uses only times through the origin. It skips {len(eval_res['skipped_harmonic'])} windows under the elapsed-history and conditioning rules.",
        "",
        "### 1.1 All-Window Model vs Persistence Summary (`N = 162` Windows, cm)",
        "",
        "| Lead | Model RMSE Mean (Median / P95 / Worst) | Persist RMSE Mean (Median / P95 / Worst) | Model MAE Mean (Median / P95 / Worst) | Model Bias Mean | Nearshore <40m Model RMSE | Mean PDE loss incl. smoothing |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for lh in (1, 3, 6, 9, 12, 15, 18, 21, 24):
        r = df_all.loc[lh]
        lines.append(
            f"| +{lh}h | {r['model_rmse_mean_cm']:.2f} ({r['model_rmse_median_cm']:.2f} / {r['model_rmse_p95_cm']:.2f} / {r['model_rmse_worst_cm']:.2f}) | "
            f"{r['persistence_rmse_mean_cm']:.2f} ({r['persistence_rmse_median_cm']:.2f} / {r['persistence_rmse_p95_cm']:.2f} / {r['persistence_rmse_worst_cm']:.2f}) | "
            f"{r['model_mae_mean_cm']:.2f} ({r['model_mae_median_cm']:.2f} / {r['model_mae_p95_cm']:.2f} / {r['model_mae_worst_cm']:.2f}) | "
            f"{r['model_bias_mean_cm']:+.2f} | {r['model_nearshore_lt40m_rmse_mean_cm']:.2f} | {r['pde_residual_mean']:.4e} |"
        )

    lines.extend([
        "",
        "### 1.2 Paired 3-Way Comparison on Harmonic-Eligible Cohort (`N = 126` Windows, `start_t = 36..161`, cm)",
        "",
        "| Lead | Model RMSE Mean (P95 / Worst) | Persist RMSE Mean (P95 / Worst) | Causal Harmonic RMSE Mean (P95 / Worst) | Model MAE Mean | Harmonic MAE Mean |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for lh in (1, 6, 12, 18, 24):
        r = df_harm.loc[lh]
        lines.append(
            f"| +{lh}h | {r['model_rmse_mean_cm']:.2f} ({r['model_rmse_p95_cm']:.2f} / {r['model_rmse_worst_cm']:.2f}) | "
            f"{r['persistence_rmse_mean_cm']:.2f} ({r['persistence_rmse_p95_cm']:.2f} / {r['persistence_rmse_worst_cm']:.2f}) | "
            f"**{r['harmonic_rmse_mean_cm']:.2f}** ({r['harmonic_rmse_p95_cm']:.2f} / {r['harmonic_rmse_worst_cm']:.2f}) | "
            f"{r['model_mae_mean_cm']:.2f} | {r['harmonic_mae_mean_cm']:.2f} |"
        )

    lines.extend([
        "",
        "### 1.3 24h Window Peak Elevation & Peak Timing Error (`N = 162` Windows)",
        f"- **Model Domain-Max Peak Error (Mean / Median / P95):** `{df_peak['model_domain_peak_err_cm'].mean():+.2f}` / `{df_peak['model_domain_peak_err_cm'].median():+.2f}` / `{np.percentile(np.abs(df_peak['model_domain_peak_err_cm']), 95):.2f} cm` (abs P95)",
        f"- **Model Pixel-Wise Temporal Peak MAE (Mean / Median):** `{df_peak['model_pixel_peak_mae_cm'].mean():.2f}` / `{df_peak['model_pixel_peak_mae_cm'].median():.2f} cm` (Persistence: `{df_peak['pers_pixel_peak_mae_cm'].mean():.2f} cm`; Causal Harmonic on N=126: `{df_peak.loc[df_peak['harmonic_eligible'], 'harmonic_pixel_peak_mae_cm'].mean():.2f} cm`)",
        f"- **Model Domain-Mean Peak Timing Error (Mean / Median Abs):** `{df_peak['model_domain_peak_timing_err_hr'].mean():+.2f}` / `{np.abs(df_peak['model_domain_peak_timing_err_hr']).median():.2f} hr`",
        "- **Storm-Surge Residual Error:** `UNAVAILABLE_NO_SEPARATE_ADCIRC_TIDE_FIELD` (raw `20230112` has only combined water level `zeta`, no `fields.htp.nc` / `fields.swl.nc`).",
        "",
        "### 1.4 Drift vs Tidal Periodicity Decomposition (Measured Findings vs Hypotheses)",
        "",
        "**Measured Findings:**",
        f"1. **Averaged across all 162 starting phases (`start_t = 0..161`),** the single-window `+6h`/`+24h` anomaly disappears: Persistence has massive semi-diurnal/diurnal phase error (`{df_all.loc[6, 'persistence_rmse_mean_cm']:.2f} cm` at `+6h` and `{df_all.loc[18, 'persistence_rmse_mean_cm']:.2f} cm` at `+18h`, dipping to `{df_all.loc[12, 'persistence_rmse_mean_cm']:.2f} cm` at `+12h` and `{df_all.loc[24, 'persistence_rmse_mean_cm']:.2f} cm` at `+24h`), whereas the adapted model achieves `{df_all.loc[1, 'model_rmse_mean_cm']:.2f} cm` at `+1h`, `{df_all.loc[6, 'model_rmse_mean_cm']:.2f} cm` at `+6h`, `{df_all.loc[12, 'model_rmse_mean_cm']:.2f} cm` at `+12h`, and `{df_all.loc[24, 'model_rmse_mean_cm']:.2f} cm` at `+24h` (`{pa162_fit['linear_drift_slope_cm_per_hr']:+.3f} cm/h` phase-averaged linear drift, $M_2$ periodic amplitude `{pa162_fit['m2_periodic_amp_cm']:.2f} cm`).",
        f"2. The saved rows share {len(drift_analysis['common_targets'])} target times across leads and {len(drift_analysis['common_paired_targets'])} for three-way scoring. Wet masks vary with origin. The fitted linear term is {fixed_fit['linear_drift_slope_cm_per_hr']:+.3f} cm/h. There are {int((np.diff([r['model_rmse_cm'] for r in drift_analysis['fixed_target_curve']]) < 0).sum())} decreases between successive leads.",
        f"3. **Variance Explained ($\\eta^2$):** Lead time explains **`{100*eta2['model_rmse_eta2']['by_lead_hr']:.1f}%`** of Model RMSE variance (vs `{100*eta2['model_rmse_eta2']['by_target_tidal_bin8']:.1f}%` by target tidal phase), whereas Persistence RMSE is dominated by phase change $\\Delta\\phi$ (`{100*eta2['persistence_rmse_eta2']['by_phase_delta_bin8']:.1f}%`).",
        f"4. **Causal harmonic on the calm case (`N = 126`):** On this calm combined-water-level case with >=36h history, causal 4-constituent harmonic OLS achieves `{df_harm.loc[1, 'harmonic_rmse_mean_cm']:.2f} cm` (`+1h`) to `{df_harm.loc[24, 'harmonic_rmse_mean_cm']:.2f} cm` (`+24h`), outperforming both the adapted neural model (`{df_harm.loc[24, 'model_rmse_mean_cm']:.2f} cm`) and persistence (`{df_harm.loc[24, 'persistence_rmse_mean_cm']:.2f} cm`).",
        "",
        "The historical training loop uses 12 steps per hour. The epoch-10 weights alone do not identify the actual training timestep or channel semantics.",
        "The 36-hour threshold and design conditioning are separate criteria. Tidal phase labels are retrospective.",
        "Legacy winds are offset and reanalysis is unavailable at the forecast origin. The legacy synthetic initial currents use future elevations. These are exploratory hindcasts.",
        f"The public listing check covers {bob_pilot['num_candidate_cyclones']} candidate dates. See the per-prefix results for access failures and listed files.",
        "",
        "## Exact Reproducible Commands (Phases 1–4)",
        "",
        "```bash",
        "# 1. Run all unit tests (Phase 1-4 verification)",
        cmds['unit_tests'],
        "",
        "# 2. Run Phase 1 (162 windows + causal harmonic) & Phase 2 audit",
        cmds['phase1_phase2'],
        "",
        "# Inspect actual archive headers before requesting any samples",
        f"{sys.executable} ai_engine/ingestion/check_bob_fields.py {out_dir / 'bob_pilot_feasibility.json'} {out_dir / 'headers.jsonl'}",
        "# Prepare matched direct and residual experiments without training",
        f"{sys.executable} ai_engine/storm_experiments.py --output {out_dir / 'preflight'}",
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_phase1_phase2_cli(args) -> int:
    """Executes Phase 1 all-window + causal harmonic evaluation and Phase 2 dataset/pilot audit."""
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.output_dir) if args.output_dir else (DATA_DIR / 'benchmarks' / f"phase1_phase2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Save both snapshots in the run directory only.
    if MANIFEST_PATH.exists():
        shutil.copy2(MANIFEST_PATH, out_dir / 'legacy_data_manifest_snapshot.json')

    dataset_manifest = build_manifest(output_path=None)
    (out_dir / 'dataset_manifest.json').write_text(json.dumps(dataset_manifest, indent=2))

    bob_pilot = verify_bob_pilot_sources(output_json=out_dir / 'bob_pilot_feasibility.json', timeout=5)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else (CHECKPOINTS_DIR / 'surge_unet_weights_epoch_10.pt')
    tensor_files = sorted(TRAINING_TENSORS_DIR.glob('structured_surge_*.nc'))
    train_files, val_files, test_files, split_meta = split_by_canonical_storm_id(tensor_files, val_fraction=0.2, test_fraction=0.2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3).to(device)
    ckpt_audit = audit_checkpoint(ckpt_path)
    ckpt_load = verify_and_load_model(model, ckpt_path, device, allow_adapted_14to19=args.allow_adapted_14to19)

    target_file = TRAINING_TENSORS_DIR / 'structured_surge_20230112.nc'
    if target_file not in tensor_files or args.hours != 24 or args.harmonic_min_history_hrs != 36:
        raise ValueError('This legacy report is specific to the Odisha 24h / 36h-history cohort')
    eval_res = run_all_windows_evaluation(
        nc_path=target_file,
        model=model,
        device=device,
        hours=args.hours,
        harmonic_min_history_hrs=args.harmonic_min_history_hrs,
        seed=args.seed,
    )

    dist_rows = summarize_horizon_distributions(eval_res['window_rows'])
    phase_rows, drift_analysis = analyze_tidal_phase_and_drift(eval_res['window_rows'])

    _write_csv(out_dir / 'window_metrics_all_162.csv', eval_res['window_rows'])
    _write_csv(out_dir / 'window_peak_metrics_162.csv', eval_res['peak_rows'])
    _write_csv(out_dir / 'horizon_distribution_summary.csv', dist_rows)
    _write_csv(out_dir / 'tidal_phase_error_summary.csv', phase_rows)
    _write_csv(out_dir / 'skipped_harmonic_windows.csv', eval_res['skipped_harmonic'])
    (out_dir / 'drift_vs_periodicity_analysis.json').write_text(json.dumps(drift_analysis, indent=2))

    _save_phase1_figures(dist_rows, eval_res['window_rows'], drift_analysis, fig_dir)

    env_info = _gather_env_git_hardware(repo_root)
    cmds = {
        'unit_tests': f"{sys.executable} -m unittest discover -s {repo_root / 'ai_engine' / 'tests'} -v",
        'phase1_phase2': (
            f"{sys.executable} {repo_root / 'ai_engine' / 'eval_rollout.py'} --benchmark --all-windows --phase2-audit "
            f"--split in-sample-exploratory --allow-adapted-14to19 --checkpoint {ckpt_path} "
            f"--harmonic-min-history-hrs {args.harmonic_min_history_hrs} --seed {args.seed} --hours {args.hours} --output-dir {out_dir}"
        ),
    }

    summary_meta = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'environment': env_info,
        'checkpoint_audit': ckpt_audit,
        'checkpoint_load': ckpt_load,
        'split_meta': split_meta,
        'eligible_24h_windows': len(eval_res['eligible_starts']),
        'excluded_shortened_starts': eval_res['excluded_shortened_starts'],
        'skipped_harmonic_count': len(eval_res['skipped_harmonic']),
        'harmonic_eligible_count': len(eval_res['eligible_starts']) - len(eval_res['skipped_harmonic']),
        'eval_wall_time_s': eval_res['elapsed_s'],
    }
    (out_dir / 'phase1_phase2_manifest.json').write_text(json.dumps(summary_meta, indent=2, default=str))

    report_md = _format_phase1_phase2_report(
        out_dir=out_dir,
        env_info=env_info,
        ckpt_audit=ckpt_audit,
        ckpt_load=ckpt_load,
        eval_res=eval_res,
        dist_rows=dist_rows,
        peak_rows=eval_res['peak_rows'],
        drift_analysis=drift_analysis,
        dataset_manifest=dataset_manifest,
        bob_pilot=bob_pilot,
        cmds=cmds,
    )
    (out_dir / 'phase1_phase2_report.md').write_text(report_md)

    logging.info(f"Phase 1 + Phase 2 evaluation package written to {out_dir} in {eval_res['elapsed_s']:.1f}s")
    return 0
