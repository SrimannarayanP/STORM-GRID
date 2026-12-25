# benchmark_eval.py
"""Reproducible audit, paired forecast benchmark, runtime/memory profiler, and sensitivity suite for STORM-GRID."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import csv
import hashlib
import json
import logging
import os
import platform
import random
import re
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

from config import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    FORECASTS_DIR,
    IN_CHANNELS,
    MAX_SURGE,
    MAX_VEL,
    PROCESSED_DIR,
    RAW_DIR,
    STD_ATM_PA,
    TRAINING_TENSORS_DIR,
    UNSTRUCTURED_DIR,
    DomainPatch,
)
from ingestion.global_catalog import GLOBAL_SEED_CATALOG, infer_file_basin_and_hemisphere, split_by_canonical_storm_id
from models.surge_dataset import J2000_EPOCH, build_forcing_seq, build_static_geo_np
from models.surge_unet import RecurrentSurgeUNet, load_checkpoint_flexible, checkpoint_state
from models.harmonics import origin_coefficients, hourly_tide
from config import SUBSTEPS_PER_HOUR


DRY_TOLERANCE_M = 0.05
MAX_ABS_VALID_ELEV_M = 50.0
DEFAULT_SENSITIVITY_SEEDS = (101, 102, 103, 104, 105)
PRIMARY_SUMMARY_HORIZONS = (1, 6, 12, 24)
EXTENDED_SUMMARY_HORIZONS = (48, 72)


class CheckpointCompatibilityError(RuntimeError):
    """Raised when a checkpoint is missing keys, has unexpected keys, non-finite weights, or incompatible shapes."""


class NonFinitePredictionError(RuntimeError):
    """Raised when a model rollout produces NaN or Inf values on valid ocean cells."""


def set_reproducible_seed(seed: int) -> None:
    """Sets Python, NumPy, and PyTorch PRNG seeds for deterministic evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _infer_epoch_from_name(name: str) -> int | None:
    m = re.search(r'epoch_(\d+)', name)
    return int(m.group(1)) if m else None


def audit_checkpoint(ckpt_path: Path) -> dict:
    """Returns cryptographic, structural, and metadata inventory for a checkpoint file."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    stat_res = ckpt_path.stat()
    raw_obj = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if not isinstance(raw_obj, dict) or not raw_obj:
        raise CheckpointCompatibilityError(f"Checkpoint {ckpt_path.name} is not a non-empty state_dict.")

    spec = raw_obj.get('spec')
    if spec is not None:
        raw_obj = checkpoint_state(raw_obj, spec['mode'])
    non_finite_keys = []
    dtypes = set()
    param_count = 0
    in_conv_shape = None
    for k, v in raw_obj.items():
        if not torch.is_tensor(v):
            raise CheckpointCompatibilityError(f"Checkpoint entry '{k}' is not a tensor.")
        dtypes.add(str(v.dtype))
        param_count += int(v.numel())
        if not bool(torch.all(torch.isfinite(v)).item()):
            non_finite_keys.append(k)
        if k == 'down1.conv.0.weight':
            in_conv_shape = list(v.shape)

    return {
        'path': str(ckpt_path),
        'name': ckpt_path.name,
        'sha256': compute_sha256(ckpt_path),
        'size_bytes': int(stat_res.st_size),
        'mtime_utc': datetime.fromtimestamp(stat_res.st_mtime, tz=timezone.utc).isoformat(),
        'inferred_epoch': _infer_epoch_from_name(ckpt_path.name),
        'tensor_count': len(raw_obj),
        'param_count': param_count,
        'dtypes': sorted(dtypes),
        'in_conv_shape': in_conv_shape,
        'non_finite_keys': non_finite_keys,
        'spec': spec,
    }


def verify_and_load_model(
    model: RecurrentSurgeUNet,
    ckpt_path: Path,
    device: torch.device,
    allow_adapted_14to19: bool = False,
) -> dict:
    """
    Strictly verifies checkpoint keys, finiteness, and tensor shapes before loading weights.
    Refuses missing keys, unexpected keys, non-finite weights, and partial/zero-padded 14ch->19ch loading
    unless allow_adapted_14to19=True is explicitly requested.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise CheckpointCompatibilityError(f"Checkpoint file does not exist: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    try:
        state_dict = checkpoint_state(state_dict, model.mode)
    except ValueError as e:
        raise CheckpointCompatibilityError(str(e)) from e
    if not isinstance(state_dict, dict) or not state_dict:
        raise CheckpointCompatibilityError(f"Invalid or empty state_dict in {ckpt_path}.")

    non_finite = [k for k, v in state_dict.items() if not torch.is_tensor(v) or not bool(torch.all(torch.isfinite(v)).item())]
    if non_finite:
        raise CheckpointCompatibilityError(f"Checkpoint {ckpt_path.name} contains non-finite or non-tensor entries: {non_finite}")

    expected_sd = model.state_dict()
    expected_keys = set(expected_sd.keys())
    found_keys = set(state_dict.keys())

    missing_keys = sorted(expected_keys - found_keys)
    unexpected_keys = sorted(found_keys - expected_keys)
    if missing_keys or unexpected_keys:
        raise CheckpointCompatibilityError(
            f"Incompatible state_dict keys in {ckpt_path.name}: missing={missing_keys}, unexpected={unexpected_keys}"
        )

    shape_mismatches = {}
    for k in sorted(expected_keys):
        if tuple(state_dict[k].shape) != tuple(expected_sd[k].shape):
            shape_mismatches[k] = {
                'checkpoint': list(state_dict[k].shape),
                'model': list(expected_sd[k].shape),
            }

    ckpt_params = sum(int(v.numel()) for v in state_dict.values())
    model_params = sum(int(p.numel()) for p in model.parameters())

    if not shape_mismatches:
        model.load_state_dict(state_dict, strict=True)
        return {
            'status': 'loaded',
            'weight_mode': 'strict_native',
            'checkpoint_name': ckpt_path.name,
            'missing_keys': [],
            'unexpected_keys': [],
            'shape_mismatches': {},
            'checkpoint_param_count': ckpt_params,
            'model_param_count': model_params,
            'untrained_zero_padded_params': 0,
            'load_description': f"native-{model.in_channels}ch ({ckpt_path.name})",
        }

    is_14_to_19_conv = (
        set(shape_mismatches.keys()) == {'down1.conv.0.weight'}
        and shape_mismatches['down1.conv.0.weight']['checkpoint'] == [64, 14, 3, 3]
        and shape_mismatches['down1.conv.0.weight']['model'] == [64, 19, 3, 3]
        and model.in_channels == 19 and model.mode == "direct"
    )

    if is_14_to_19_conv:
        zero_padded_count = 64 * 5 * 3 * 3
        if not allow_adapted_14to19:
            raise CheckpointCompatibilityError(
                f"Strict weight verification refused {ckpt_path.name}: 'down1.conv.0.weight' shape "
                f"{shape_mismatches['down1.conv.0.weight']['checkpoint']} != {shape_mismatches['down1.conv.0.weight']['model']}. "
                f"Adapting 14ch->19ch zero-initializes {zero_padded_count} parameters (channels 3..7: p_deficit, sin_lat, cos_lat, sin_lon, cos_lon). "
                "Pass --allow-adapted-14to19 only for explicitly labeled adapted exploratory runs."
            )

        desc = load_checkpoint_flexible(model, ckpt_path, device)
        return {
            'status': 'loaded_adapted',
            'weight_mode': 'adapted_14ch_to_19ch_2880_zero_padded',
            'checkpoint_name': ckpt_path.name,
            'missing_keys': [],
            'unexpected_keys': [],
            'shape_mismatches': shape_mismatches,
            'checkpoint_param_count': ckpt_params,
            'model_param_count': model_params,
            'untrained_zero_padded_params': zero_padded_count,
            'load_description': desc,
        }

    raise CheckpointCompatibilityError(
        f"Incompatible tensor shapes in {ckpt_path.name}: {json.dumps(shape_mismatches)}"
    )


def _normalize_storm_token(basin: str, raw_name: str, year: str) -> str:
    clean = raw_name.strip().lower()
    clean = re.sub(r'_(?:i|ii|iii|iv|ex|dateline)$', '', clean)
    clean = re.sub(r'[^a-z0-9]', '', clean)
    if clean.startswith('calmtide'):
        clean = 'calmtide'
    return f"{basin.upper()}_{clean}_{year}"


def canonicalize_storm_id(nc_path: Path) -> dict:
    """
    Resolves a NetCDF file or catalog tag to a canonical storm identifier, tracking legacy aliases
    and flagging unresolved files when provenance cannot be matched to a known storm/catalog ID.
    """
    nc_path = Path(nc_path)
    stem = nc_path.stem.replace('structured_surge_', '').replace('unstructured_surge_', '')
    attrs = {}
    if nc_path.exists():
        try:
            with xr.open_dataset(nc_path, engine='h5netcdf') as ds:
                attrs = dict(ds.attrs)
        except Exception:
            attrs = {}

    patch_id = str(attrs.get('patch_id', ''))
    event_id_attr = str(attrs.get('event_id', '')).strip()
    storm_name_attr = str(attrs.get('storm_name', '')).strip()
    basin_attr = str(attrs.get('basin', '')).strip().upper()
    date_attr = str(attrs.get('date_str', '')).strip()

    catalog_by_id = {ev.event_id: ev for ev in GLOBAL_SEED_CATALOG}
    catalog_by_date_patch = {(ev.date_str, ev.patch.patch_id): ev for ev in GLOBAL_SEED_CATALOG}

    if event_id_attr and event_id_attr in catalog_by_id:
        ev = catalog_by_id[event_id_attr]
        return {
            'file': nc_path.name,
            'raw_stem': stem,
            'catalog_event_id': ev.event_id,
            'canonical_storm_id': _normalize_storm_token(ev.basin, ev.storm_name, ev.date_str[:4]),
            'patch_id': patch_id or ev.patch.patch_id,
            'basin': ev.basin,
            'hemisphere': ev.hemisphere,
            'resolution_status': 'resolved_exact_catalog',
        }

    if stem in catalog_by_id:
        ev = catalog_by_id[stem]
        return {
            'file': nc_path.name,
            'raw_stem': stem,
            'catalog_event_id': ev.event_id,
            'canonical_storm_id': _normalize_storm_token(ev.basin, ev.storm_name, ev.date_str[:4]),
            'patch_id': patch_id or ev.patch.patch_id,
            'basin': ev.basin,
            'hemisphere': ev.hemisphere,
            'resolution_status': 'resolved_exact_catalog',
        }

    # Check legacy date-only alias (e.g. '20230112' on 'odisha_ind' -> NI_tide_20230112_odisha)
    if (stem, patch_id) in catalog_by_date_patch:
        ev = catalog_by_date_patch[(stem, patch_id)]
        return {
            'file': nc_path.name,
            'raw_stem': stem,
            'catalog_event_id': ev.event_id,
            'canonical_storm_id': _normalize_storm_token(ev.basin, ev.storm_name, ev.date_str[:4]),
            'patch_id': patch_id or ev.patch.patch_id,
            'basin': ev.basin,
            'hemisphere': ev.hemisphere,
            'resolution_status': 'resolved_legacy_alias',
        }

    # Parse structured event_id pattern BASIN_name_YYYYMMDD_patch
    m = re.match(r'^([A-Z]{2})_([a-zA-Z0-9]+)_(\d{8})(?:_.*)?$', stem)
    if m:
        basin, sname, yyyymmdd = m.group(1), m.group(2), m.group(3)
        hemi = 'SH' if basin in ('SI', 'SP') else 'NH'
        return {
            'file': nc_path.name,
            'raw_stem': stem,
            'catalog_event_id': stem,
            'canonical_storm_id': _normalize_storm_token(basin, sname, yyyymmdd[:4]),
            'patch_id': patch_id or 'unknown',
            'basin': basin,
            'hemisphere': hemi,
            'resolution_status': 'resolved_parsed_id',
        }

    if storm_name_attr and basin_attr and len(date_attr) >= 4:
        hemi = 'SH' if basin_attr in ('SI', 'SP') else 'NH'
        return {
            'file': nc_path.name,
            'raw_stem': stem,
            'catalog_event_id': event_id_attr or stem,
            'canonical_storm_id': _normalize_storm_token(basin_attr, storm_name_attr, date_attr[:4]),
            'patch_id': patch_id or 'unknown',
            'basin': basin_attr,
            'hemisphere': hemi,
            'resolution_status': 'resolved_attrs',
        }

    basin_fb, hemi_fb = infer_file_basin_and_hemisphere(nc_path) if nc_path.exists() else ('UNKNOWN', 'UNKNOWN')
    return {
        'file': nc_path.name,
        'raw_stem': stem,
        'catalog_event_id': None,
        'canonical_storm_id': f"UNRESOLVED_{stem}",
        'patch_id': patch_id or 'unknown',
        'basin': basin_fb,
        'hemisphere': hemi_fb,
        'resolution_status': 'unresolved',
    }


def check_split_storm_overlap(
    train_paths: list[Path],
    val_paths: list[Path],
    test_paths: list[Path] = (),
) -> dict:
    """Checks train/val/test splits for canonical storm leakage, patch overlap, alias collisions, and unresolved IDs."""
    splits = {'train': list(train_paths), 'val': list(val_paths), 'test': list(test_paths)}
    records = []
    by_split_storms: dict[str, set[str]] = {k: set() for k in splits}
    by_split_patches: dict[str, set[str]] = {k: set() for k in splits}
    unresolved_files = []
    alias_collisions = []

    seen_canon_files: dict[str, list[tuple[str, str]]] = {}
    for split_name, paths in splits.items():
        for p in paths:
            info = canonicalize_storm_id(Path(p))
            info['split'] = split_name
            records.append(info)
            cid = info['canonical_storm_id']
            pid = info['patch_id']
            by_split_storms[split_name].add(cid)
            if pid and pid != 'unknown':
                by_split_patches[split_name].add(pid)
            if info['resolution_status'] == 'unresolved':
                unresolved_files.append(info['file'])
            seen_canon_files.setdefault(cid, []).append((split_name, info['file']))

    for cid, entries in seen_canon_files.items():
        if len(entries) > 1:
            alias_collisions.append({'canonical_storm_id': cid, 'entries': entries})

    overlap_tv = sorted(by_split_storms['train'] & by_split_storms['val'])
    overlap_tt = sorted(by_split_storms['train'] & by_split_storms['test'])
    overlap_vt = sorted(by_split_storms['val'] & by_split_storms['test'])
    overlapping_storms = sorted(set(overlap_tv) | set(overlap_tt) | set(overlap_vt))

    patch_overlap_tv = sorted(by_split_patches['train'] & by_split_patches['val'])
    patch_overlap_tt = sorted(by_split_patches['train'] & by_split_patches['test'])
    patch_overlap_vt = sorted(by_split_patches['val'] & by_split_patches['test'])

    return {
        'records': records,
        'overlapping_canonical_storms': overlapping_storms,
        'overlap_train_val': overlap_tv,
        'overlap_train_test': overlap_tt,
        'overlap_val_test': overlap_vt,
        'overlapping_patches_train_val': patch_overlap_tv,
        'overlapping_patches_train_test': patch_overlap_tt,
        'overlapping_patches_val_test': patch_overlap_vt,
        'alias_collisions': alias_collisions,
        'unresolved_files': unresolved_files,
        'has_storm_leakage': len(overlapping_storms) > 0,
    }


def audit_global_catalog_collisions() -> dict:
    """Audits GLOBAL_SEED_CATALOG for multi-entry canonical storms and shared spatial patches."""
    by_canon: dict[str, list[str]] = {}
    by_patch: dict[str, list[str]] = {}
    for ev in GLOBAL_SEED_CATALOG:
        cid = _normalize_storm_token(ev.basin, ev.storm_name, ev.date_str[:4])
        by_canon.setdefault(cid, []).append(ev.event_id)
        by_patch.setdefault(ev.patch.patch_id, []).append(ev.event_id)
    return {
        'total_seed_events': len(GLOBAL_SEED_CATALOG),
        'unique_canonical_storms': len(by_canon),
        'multi_entry_canonical_storms': {k: v for k, v in by_canon.items() if len(v) > 1},
        'shared_patches': {k: v for k, v in by_patch.items() if len(v) > 1},
    }


def validate_hourly_timestamps(times_np: np.ndarray, start_t: int, requested_hrs: int) -> dict:
    """
    Verifies uniform 1-hour spacing from start_t and never relabels a shorter series as +requested_hrs.
    """
    t_dt = pd.to_datetime(times_np).to_numpy(dtype='datetime64[ns]')
    n_total = len(t_dt)
    if start_t < 0 or start_t >= n_total:
        raise IndexError(f"start_t={start_t} out of bounds for {n_total} timesteps.")

    avail_steps = n_total - 1 - start_t
    max_check = min(requested_hrs, avail_steps)
    contiguous_valid_hrs = 0
    discontinuity_step = None
    step_deltas_hr = []

    for h in range(1, max_check + 1):
        dt_step_hr = float((t_dt[start_t + h] - t_dt[start_t + h - 1]) / np.timedelta64(1, 'h'))
        lead_hr = float((t_dt[start_t + h] - t_dt[start_t]) / np.timedelta64(1, 'h'))
        step_deltas_hr.append(dt_step_hr)
        if abs(dt_step_hr - 1.0) > 1e-3 or abs(lead_hr - float(h)) > 1e-3:
            discontinuity_step = h
            break
        contiguous_valid_hrs = h

    return {
        'n_total_timesteps': int(n_total),
        'start_t': int(start_t),
        'init_time_utc': pd.Timestamp(t_dt[start_t]).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'requested_hrs': int(requested_hrs),
        'available_raw_hrs': int(avail_steps),
        'contiguous_valid_hrs': int(contiguous_valid_hrs),
        'is_shortened': bool(contiguous_valid_hrs < requested_hrs),
        'has_timestamp_discontinuity': discontinuity_step is not None,
        'discontinuity_step': discontinuity_step,
        'timestamps_utc': [pd.Timestamp(x).strftime('%Y-%m-%dT%H:%M:%SZ') for x in t_dt[start_t:start_t + contiguous_valid_hrs + 1]],
    }


def build_valid_ocean_mask(
    topo_raw: np.ndarray,
    ref_t0_raw: np.ndarray,
    ref_tlead_raw: np.ndarray,
    dry_tolerance_m: float = DRY_TOLERANCE_M,
    max_abs_valid_m: float = MAX_ABS_VALID_ELEV_M,
) -> tuple[np.ndarray, dict]:
    """
    Constructs the paired evaluation ocean mask:
      1. Static ocean: topo finite and topo < 0.0
      2. Valid finite reference elevation within [-50, +50] m at both t0 and tlead
      3. Physically wet water column (ref_h - topo > 0.05 m) at both t0 and tlead
    """
    static_ocean = np.isfinite(topo_raw) & (topo_raw < 0.0)
    ref_ok_t0 = np.isfinite(ref_t0_raw) & (np.abs(ref_t0_raw) <= max_abs_valid_m)
    ref_ok_tlead = np.isfinite(ref_tlead_raw) & (np.abs(ref_tlead_raw) <= max_abs_valid_m)
    ref_ok = ref_ok_t0 & ref_ok_tlead
    wet_ok = ((ref_t0_raw - topo_raw) > dry_tolerance_m) & ((ref_tlead_raw - topo_raw) > dry_tolerance_m)

    valid_mask = static_ocean & ref_ok & wet_ok

    n_static = int(static_ocean.sum())
    n_valid = int(valid_mask.sum())
    n_invalid_ref = int((static_ocean & (~ref_ok)).sum())
    n_dry_intertidal = int((static_ocean & ref_ok & (~wet_ok)).sum())

    return valid_mask, {
        'static_ocean_cells': n_static,
        'valid_ocean_cells': n_valid,
        'excluded_invalid_ref_cells': n_invalid_ref,
        'excluded_dry_intertidal_cells': n_dry_intertidal,
        'excluded_total_ocean_cells': n_static - n_valid,
    }


def compute_elevation_metrics_cm(pred_m: np.ndarray, ref_m: np.ndarray, valid_mask: np.ndarray) -> dict:
    """Computes RMSE, MAE, and signed bias (pred - ref) in cm over valid_mask, failing on non-finite predictions."""
    n_valid = int(valid_mask.sum())
    if n_valid == 0:
        raise ValueError("Cannot compute metrics with zero valid ocean cells.")

    pred_vals = pred_m[valid_mask]
    non_finite_cnt = int((~np.isfinite(pred_vals)).sum())
    if non_finite_cnt > 0:
        raise NonFinitePredictionError(
            f"Model predicted {non_finite_cnt} non-finite (NaN/Inf) value(s) inside {n_valid} valid ocean cells."
        )

    ref_vals = ref_m[valid_mask]
    err_cm = (pred_vals.astype(np.float64) - ref_vals.astype(np.float64)) * 100.0
    rmse_cm = float(np.sqrt(np.mean(err_cm ** 2)))
    mae_cm = float(np.mean(np.abs(err_cm)))
    bias_cm = float(np.mean(err_cm))
    max_abs_err_cm = float(np.max(np.abs(err_cm)))

    return {
        'rmse_cm': rmse_cm,
        'mae_cm': mae_cm,
        'bias_cm': bias_cm,
        'max_abs_err_cm': max_abs_err_cm,
        'n_valid_cells': n_valid,
    }


def compute_relative_rmse_reduction_pct(model_rmse_cm: float, persistence_rmse_cm: float) -> float:
    """Computes 100 * (persistence - model) / persistence; returns NaN when denominator is 0."""
    if not np.isfinite(persistence_rmse_cm) or persistence_rmse_cm == 0.0:
        return float('nan')
    return float(100.0 * (persistence_rmse_cm - model_rmse_cm) / persistence_rmse_cm)


def bootstrap_paired_storm_diffs(
    storm_diffs: np.ndarray,
    seed: int = 42,
    n_boot: int = 10000,
) -> dict:
    """Computes storm-level percentile bootstrap 95% CI when n_storms >= 2; flags small samples."""
    arr = np.asarray(storm_diffs, dtype=np.float64)
    n_storms = len(arr)
    if n_storms < 2:
        return {
            'status': 'UNAVAILABLE_N_LT_2',
            'n_storms': int(n_storms),
            'mean_diff': float(arr[0]) if n_storms == 1 else float('nan'),
            'ci95_low': float('nan'),
            'ci95_high': float('nan'),
            'small_sample_flag': True,
        }

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_storms, size=(n_boot, n_storms))
    boot_means = arr[boot_idx].mean(axis=1)
    return {
        'status': 'OK',
        'n_storms': int(n_storms),
        'mean_diff': float(arr.mean()),
        'ci95_low': float(np.percentile(boot_means, 2.5)),
        'ci95_high': float(np.percentile(boot_means, 97.5)),
        'small_sample_flag': bool(n_storms < 5),
    }


def _load_storm_cube_raw(nc_path: Path) -> dict:
    """Loads raw un-imputed fields from a structured NetCDF cube alongside DomainPatch metadata."""
    with xr.open_dataset(nc_path, engine='h5netcdf') as ds:
        patch = DomainPatch.from_dataset(ds)
        topo_raw = ds['topo'].values.astype(np.float32)
        h_raw = ds['surge_h'].values.astype(np.float32)
        u_raw = ds['surge_u'].values.astype(np.float32)
        v_raw = ds['surge_v'].values.astype(np.float32)
        wu_raw = ds['wind_u'].values.astype(np.float32)
        wv_raw = ds['wind_v'].values.astype(np.float32)
        if 'msl' in ds.data_vars:
            msl_raw = ds['msl'].values.astype(np.float32)
        else:
            msl_raw = np.full_like(wu_raw, STD_ATM_PA, dtype=np.float32)
        times_raw = ds['time'].values
        attrs = dict(ds.attrs)

    return {
        'patch': patch,
        'topo_raw': topo_raw,
        'h_raw': h_raw,
        'u_raw': u_raw,
        'v_raw': v_raw,
        'wu_raw': wu_raw,
        'wv_raw': wv_raw,
        'msl_raw': msl_raw,
        'times_raw': times_raw,
        'attrs': attrs,
    }


def run_paired_window_rollout(
    nc_path: Path,
    model: RecurrentSurgeUNet,
    device: torch.device,
    requested_hrs: int = 24,
    start_t: int = 0,
    sub_steps_per_hr: int = SUBSTEPS_PER_HOUR,
    seed: int = 42,
    h0_override_m: np.ndarray | None = None,
    capture_leads: tuple[int, ...] = (1, 6, 12, 24, 48, 72),
    spatial_weighting: str = 'uniform_valid_ocean_cell',
) -> dict:
    """
    Runs one paired autoregressive forecast vs persistence rollout from start_t.
    Initializes [h0, u0, v0] from reference at start_t (or h0_override_m for P1 perturbation),
    resets recurrent ConvLSTM state to None, and feeds back only model predictions.
    """
    set_reproducible_seed(seed)
    nc_path = Path(nc_path)
    cube = _load_storm_cube_raw(nc_path)
    storm_meta = canonicalize_storm_id(nc_path)

    ts_info = validate_hourly_timestamps(cube['times_raw'], start_t=start_t, requested_hrs=requested_hrs)
    eval_hrs = ts_info['contiguous_valid_hrs']
    if eval_hrs <= 0:
        raise ValueError(f"No contiguous hourly rollout steps available from start_t={start_t} in {nc_path.name}.")

    patch: DomainPatch = cube['patch']
    topo_raw = cube['topo_raw']
    topo_in = np.nan_to_num(topo_raw, nan=0.0).astype(np.float32)

    h_raw = cube['h_raw']
    h0_ref = h_raw[start_t]
    h0_in = np.nan_to_num(h0_override_m if h0_override_m is not None else h0_ref, nan=0.0).astype(np.float32)
    u0_in = np.nan_to_num(cube['u_raw'][start_t], nan=0.0).astype(np.float32)
    v0_in = np.nan_to_num(cube['v_raw'][start_t], nan=0.0).astype(np.float32)

    wu_in = np.nan_to_num(cube['wu_raw'], nan=0.0).astype(np.float32)
    wv_in = np.nan_to_num(cube['wv_raw'], nan=0.0).astype(np.float32)
    msl_in = np.nan_to_num(cube['msl_raw'], nan=STD_ATM_PA).astype(np.float32)
    p_def_in = (STD_ATM_PA - msl_in).astype(np.float32)

    t_hrs = ((cube['times_raw'] - J2000_EPOCH) / np.timedelta64(1, 'h')).astype(np.float64)

    static_geo_t = torch.from_numpy(build_static_geo_np(topo_in, patch)).unsqueeze(0).to(device)
    scale_fluid = torch.tensor([MAX_SURGE, MAX_VEL, MAX_VEL], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    curr_fluid = torch.from_numpy(np.stack([h0_in, u0_in, v0_in], axis=0)).unsqueeze(0).to(device=device, dtype=torch.float32)
    curr_fluid_scaled = (curr_fluid / scale_fluid).clone()

    if sub_steps_per_hr != SUBSTEPS_PER_HOUR:
        raise ValueError('Inference timestep mismatch')
    beta = None
    if model.mode == 'residual':
        history = h_raw[:start_t+1].copy()
        if h0_override_m is not None:
            history[-1] = h0_override_m
        beta = origin_coefficients(t_hrs, history, topo_raw, start_t)[None].to(device)
    # Reset recurrent ConvLSTM state explicitly before rollout
    hidden_state = None
    model.eval()

    lead_rows = []
    snapshots = {}
    static_ocean_only_diag = {}

    with torch.inference_mode():
        for lead_h in range(1, eval_hrs + 1):
            t0_idx = start_t + lead_h - 1
            t1_idx = start_t + lead_h

            m_t0 = torch.from_numpy(np.stack([wu_in[t0_idx], wv_in[t0_idx], p_def_in[t0_idx]], axis=0)).unsqueeze(0).to(device)
            m_t1 = torch.from_numpy(np.stack([wu_in[t1_idx], wv_in[t1_idx], p_def_in[t1_idx]], axis=0)).unsqueeze(0).to(device)

            forcing_seq = build_forcing_seq(static_geo_t, m_t0, m_t1, float(t_hrs[t0_idx]), sub_steps_per_hr)
            pred_seq_scaled, hidden_state = model(forcing_seq, curr_fluid_scaled, hidden_state=hidden_state,
                                                    return_hidden=True, tide_scaled=hourly_tide(beta, lead_h-1))
            curr_fluid_scaled = pred_seq_scaled[:, -1]

            pred_h_m = (curr_fluid_scaled[0, 0].detach().cpu().numpy() * MAX_SURGE).astype(np.float32)
            ref_h_m = h_raw[t1_idx]
            pers_h_m = h0_ref

            valid_mask, mask_counts = build_valid_ocean_mask(topo_raw, h0_ref, ref_h_m, dry_tolerance_m=DRY_TOLERANCE_M)
            m_metrics = compute_elevation_metrics_cm(pred_h_m, ref_h_m, valid_mask)
            p_metrics = compute_elevation_metrics_cm(pers_h_m, ref_h_m, valid_mask)
            rel_red_pct = compute_relative_rmse_reduction_pct(m_metrics['rmse_cm'], p_metrics['rmse_cm'])

            static_mask = np.isfinite(topo_raw) & (topo_raw < 0.0) & np.isfinite(ref_h_m)
            static_diag_m = compute_elevation_metrics_cm(pred_h_m, ref_h_m, static_mask)
            static_diag_p = compute_elevation_metrics_cm(pers_h_m, ref_h_m, static_mask)
            if lead_h in capture_leads:
                static_ocean_only_diag[lead_h] = {
                    'model_rmse_cm': static_diag_m['rmse_cm'],
                    'pers_rmse_cm': static_diag_p['rmse_cm'],
                    'n_cells': static_diag_m['n_valid_cells'],
                }

            valid_time_utc = ts_info['timestamps_utc'][lead_h]
            lead_rows.append({
                'file': nc_path.name,
                'canonical_storm_id': storm_meta['canonical_storm_id'],
                'catalog_event_id': storm_meta['catalog_event_id'] or '',
                'resolution_status': storm_meta['resolution_status'],
                'basin': storm_meta['basin'],
                'hemisphere': storm_meta['hemisphere'],
                'patch_id': patch.patch_id,
                'start_t': int(start_t),
                'init_time_utc': ts_info['init_time_utc'],
                'lead_hr': int(lead_h),
                'requested_hrs': int(requested_hrs),
                'actual_max_lead_hr': int(eval_hrs),
                'is_shortened_rollout': bool(ts_info['is_shortened']),
                'valid_time_utc': valid_time_utc,
                'spatial_weighting': spatial_weighting,
                'static_ocean_cells': mask_counts['static_ocean_cells'],
                'valid_ocean_cells': mask_counts['valid_ocean_cells'],
                'excluded_invalid_ref_cells': mask_counts['excluded_invalid_ref_cells'],
                'excluded_dry_intertidal_cells': mask_counts['excluded_dry_intertidal_cells'],
                'excluded_total_ocean_cells': mask_counts['excluded_total_ocean_cells'],
                'model_rmse_cm': m_metrics['rmse_cm'],
                'model_mae_cm': m_metrics['mae_cm'],
                'model_bias_cm': m_metrics['bias_cm'],
                'persistence_rmse_cm': p_metrics['rmse_cm'],
                'persistence_mae_cm': p_metrics['mae_cm'],
                'persistence_bias_cm': p_metrics['bias_cm'],
                'rel_rmse_reduction_pct': rel_red_pct,
                'rmse_diff_model_minus_pers_cm': m_metrics['rmse_cm'] - p_metrics['rmse_cm'],
            })

            if lead_h in capture_leads:
                snapshots[lead_h] = {
                    'lead_hr': int(lead_h),
                    'valid_time_utc': valid_time_utc,
                    'topo_m': topo_raw.copy(),
                    'ref_m': ref_h_m.copy(),
                    'pred_m': pred_h_m.copy(),
                    'pers_m': pers_h_m.copy(),
                    'valid_mask': valid_mask.copy(),
                    'model_rmse_cm': m_metrics['rmse_cm'],
                    'persistence_rmse_cm': p_metrics['rmse_cm'],
                    'model_bias_cm': m_metrics['bias_cm'],
                    'persistence_bias_cm': p_metrics['bias_cm'],
                }

    return {
        'file': nc_path.name,
        'storm_meta': storm_meta,
        'patch': patch.to_attrs(),
        'timestamp_audit': ts_info,
        'lead_rows': lead_rows,
        'snapshots': snapshots,
        'static_ocean_only_diag': static_ocean_only_diag,
    }


def aggregate_storm_equal_summary(
    all_rows: list[dict],
    primary_horizon: int = 24,
    summary_horizons: tuple[int, ...] = (1, 6, 12, 24, 48, 72),
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """
    Aggregates window-level metrics -> within-storm mean -> equal-weight across storms.
    Uses a fixed complete cohort for primary leads (<= primary_horizon), excluding shortened rollouts.
    Includes extended leads (> primary_horizon) only for storms with complete data at that exact lead.
    """
    if not all_rows:
        return [], {'primary_cohort_storms': [], 'excluded_shortened_windows': [], 'bootstrap': {}}

    df = pd.DataFrame(all_rows)
    window_max_lead = df.groupby(['canonical_storm_id', 'file', 'start_t'])['lead_hr'].max().reset_index()

    # A missing extended horizon does not invalidate a completed primary forecast.
    keys = ['canonical_storm_id', 'file', 'start_t']
    complete = df.groupby(keys)['lead_hr'].transform('max') >= primary_horizon
    primary_windows = window_max_lead[window_max_lead['lead_hr'] >= primary_horizon]
    excluded_windows = window_max_lead[window_max_lead['lead_hr'] < primary_horizon]
    primary_storms = sorted(primary_windows['canonical_storm_id'].unique().tolist())

    summary_rows = []
    bootstrap_by_lead = {}

    for lead_h in sorted(set(summary_horizons)):
        if lead_h <= primary_horizon:
            sub = df[(df['lead_hr'] == lead_h) & complete]
            cohort_label = f'fixed_complete_0_to_{primary_horizon}h'
        else:
            complete_ext = window_max_lead[window_max_lead['lead_hr'] >= lead_h]
            ext_storms = sorted(complete_ext['canonical_storm_id'].unique().tolist())
            if not ext_storms:
                continue
            sub = df[(df['lead_hr'] == lead_h) & (df['canonical_storm_id'].isin(ext_storms))]
            cohort_label = f'complete_extended_{lead_h}h'

        if sub.empty:
            continue

        # Average across windows within each canonical storm, then give each storm equal weight
        per_storm = sub.groupby('canonical_storm_id', as_index=False).agg({
            'model_rmse_cm': 'mean',
            'model_mae_cm': 'mean',
            'model_bias_cm': 'mean',
            'persistence_rmse_cm': 'mean',
            'persistence_mae_cm': 'mean',
            'persistence_bias_cm': 'mean',
            'rmse_diff_model_minus_pers_cm': 'mean',
            'valid_ocean_cells': 'mean',
            'excluded_total_ocean_cells': 'mean',
        })

        n_storms = int(len(per_storm))
        n_windows = int(len(sub))
        m_rmse = float(per_storm['model_rmse_cm'].mean())
        m_mae = float(per_storm['model_mae_cm'].mean())
        m_bias = float(per_storm['model_bias_cm'].mean())
        p_rmse = float(per_storm['persistence_rmse_cm'].mean())
        p_mae = float(per_storm['persistence_mae_cm'].mean())
        p_bias = float(per_storm['persistence_bias_cm'].mean())
        rel_red = compute_relative_rmse_reduction_pct(m_rmse, p_rmse)

        boot = bootstrap_paired_storm_diffs(per_storm['rmse_diff_model_minus_pers_cm'].values, seed=seed)
        bootstrap_by_lead[int(lead_h)] = boot

        summary_rows.append({
            'lead_hr': int(lead_h),
            'cohort': cohort_label,
            'n_storms': n_storms,
            'n_windows': n_windows,
            'mean_valid_ocean_cells': float(per_storm['valid_ocean_cells'].mean()),
            'mean_excluded_ocean_cells': float(per_storm['excluded_total_ocean_cells'].mean()),
            'model_rmse_cm': m_rmse,
            'model_mae_cm': m_mae,
            'model_bias_cm': m_bias,
            'persistence_rmse_cm': p_rmse,
            'persistence_mae_cm': p_mae,
            'persistence_bias_cm': p_bias,
            'rel_rmse_reduction_pct': rel_red,
            'mean_diff_model_minus_pers_cm': float(per_storm['rmse_diff_model_minus_pers_cm'].mean()),
            'boot_ci95_low_cm': boot['ci95_low'],
            'boot_ci95_high_cm': boot['ci95_high'],
            'bootstrap_status': boot['status'],
        })

    return summary_rows, {
        'primary_cohort_storms': primary_storms,
        'excluded_shortened_windows': excluded_windows.to_dict(orient='records'),
        'bootstrap_by_lead': bootstrap_by_lead,
    }


def benchmark_rollout_runtime(
    nc_path: Path,
    model: RecurrentSurgeUNet,
    device: torch.device,
    rollout_hrs: int = 24,
    start_t: int = 0,
    sub_steps_per_hr: int = SUBSTEPS_PER_HOUR,
    warmup_repeats: int = 3,
    timed_repeats: int = 20,
) -> tuple[dict, list[dict]]:
    """
    Measures pure 24-hour autoregressive model rollout runtime and peak GPU memory at batch_size=1.
    Excludes file I/O, plotting, and network access from the timed region.
    """
    cube = _load_storm_cube_raw(nc_path)
    ts_info = validate_hourly_timestamps(cube['times_raw'], start_t=start_t, requested_hrs=rollout_hrs)
    if ts_info['contiguous_valid_hrs'] < rollout_hrs:
        raise ValueError(f"Runtime benchmark requires {rollout_hrs} contiguous hourly steps, got {ts_info['contiguous_valid_hrs']}.")

    patch: DomainPatch = cube['patch']
    topo_in = np.nan_to_num(cube['topo_raw'], nan=0.0).astype(np.float32)
    h0_in = np.nan_to_num(cube['h_raw'][start_t], nan=0.0).astype(np.float32)
    u0_in = np.nan_to_num(cube['u_raw'][start_t], nan=0.0).astype(np.float32)
    v0_in = np.nan_to_num(cube['v_raw'][start_t], nan=0.0).astype(np.float32)
    wu_in = np.nan_to_num(cube['wu_raw'], nan=0.0).astype(np.float32)
    wv_in = np.nan_to_num(cube['wv_raw'], nan=0.0).astype(np.float32)
    msl_in = np.nan_to_num(cube['msl_raw'], nan=STD_ATM_PA).astype(np.float32)
    p_def_in = (STD_ATM_PA - msl_in).astype(np.float32)
    t_hrs = ((cube['times_raw'] - J2000_EPOCH) / np.timedelta64(1, 'h')).astype(np.float64)

    static_geo_t = torch.from_numpy(build_static_geo_np(topo_in, patch)).unsqueeze(0).to(device)
    scale_fluid = torch.tensor([MAX_SURGE, MAX_VEL, MAX_VEL], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    init_fluid_scaled = torch.from_numpy(np.stack([h0_in, u0_in, v0_in], axis=0)).unsqueeze(0).to(device=device, dtype=torch.float32) / scale_fluid

    # Pre-stage all 24 hourly forcing tensors on device outside the timed loop
    forcing_hours = []
    for h in range(1, rollout_hrs + 1):
        t0_idx = start_t + h - 1
        t1_idx = start_t + h
        m_t0 = torch.from_numpy(np.stack([wu_in[t0_idx], wv_in[t0_idx], p_def_in[t0_idx]], axis=0)).unsqueeze(0).to(device)
        m_t1 = torch.from_numpy(np.stack([wu_in[t1_idx], wv_in[t1_idx], p_def_in[t1_idx]], axis=0)).unsqueeze(0).to(device)
        forcing_hours.append(build_forcing_seq(static_geo_t, m_t0, m_t1, float(t_hrs[t0_idx]), sub_steps_per_hr))

    model.eval()
    is_cuda = (device.type == 'cuda')
    dtype_str = str(next(model.parameters()).dtype)
    device_label = torch.cuda.get_device_name(device) if is_cuda else 'cpu'
    input_shape_str = f"(1, {IN_CHANNELS}, {patch.resolution}, {patch.resolution}) x {rollout_hrs * sub_steps_per_hr} sub-steps"

    def _run_once():
        curr_state = init_fluid_scaled.clone()
        hidden = None
        with torch.inference_mode():
            for fseq in forcing_hours:
                pred_seq, hidden = model(fseq, curr_state, hidden_state=hidden, return_hidden=True)
                curr_state = pred_seq[:, -1]
        return curr_state

    for _ in range(warmup_repeats):
        _run_once()
        if is_cuda:
            torch.cuda.synchronize(device)

    repeat_rows = []
    for rep_idx in range(1, timed_repeats + 1):
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        t_start = time.perf_counter()
        _run_once()
        if is_cuda:
            torch.cuda.synchronize(device)
        elapsed_s = time.perf_counter() - t_start

        peak_mib = (float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)) if is_cuda else 'UNAVAILABLE'
        repeat_rows.append({
            'row_type': 'repeat',
            'repeat_idx': rep_idx,
            'warmup_repeats': warmup_repeats,
            'timed_repeats': timed_repeats,
            'rollout_hrs': rollout_hrs,
            'sub_steps_total': rollout_hrs * sub_steps_per_hr,
            'batch_size': 1,
            'device': device_label,
            'dtype': dtype_str,
            'input_shape': input_shape_str,
            'elapsed_s': float(elapsed_s),
            'peak_allocated_gpu_mib': peak_mib,
        })

    times_arr = np.array([r['elapsed_s'] for r in repeat_rows], dtype=np.float64)
    peaks = [r['peak_allocated_gpu_mib'] for r in repeat_rows if isinstance(r['peak_allocated_gpu_mib'], float)]
    peak_max_mib = float(max(peaks)) if peaks else 'UNAVAILABLE'

    summary = {
        'row_type': 'summary',
        'repeat_idx': 0,
        'warmup_repeats': warmup_repeats,
        'timed_repeats': timed_repeats,
        'rollout_hrs': rollout_hrs,
        'sub_steps_total': rollout_hrs * sub_steps_per_hr,
        'batch_size': 1,
        'device': device_label,
        'dtype': dtype_str,
        'input_shape': input_shape_str,
        'median_s': float(np.median(times_arr)),
        'p95_s': float(np.percentile(times_arr, 95)),
        'mean_s': float(np.mean(times_arr)),
        'std_s': float(np.std(times_arr, ddof=1)) if len(times_arr) > 1 else 0.0,
        'min_s': float(np.min(times_arr)),
        'max_s': float(np.max(times_arr)),
        'peak_allocated_gpu_mib': peak_max_mib,
    }
    return summary, repeat_rows


def run_initial_state_sensitivity(
    nc_path: Path,
    model: RecurrentSurgeUNet,
    device: torch.device,
    rollout_hrs: int = 24,
    start_t: int = 0,
    noise_levels_cm: tuple[float, ...] = (5.0, 10.0),
    seeds: tuple[int, ...] = DEFAULT_SENSITIVITY_SEEDS,
) -> tuple[list[dict], list[dict]]:
    """
    P1 controlled sensitivity test: compares exact initial state against zero-mean Gaussian noise
    (5 cm and 10 cm SD) added solely to h0 on valid ocean cells, across 5 seeds per level.
    Velocities, forcing, and weights remain fixed; recurrent state is reset before each rollout.
    """
    cube = _load_storm_cube_raw(nc_path)
    topo_raw = cube['topo_raw']
    h0_ref = cube['h_raw'][start_t]
    valid_t0, _ = build_valid_ocean_mask(topo_raw, h0_ref, h0_ref, dry_tolerance_m=DRY_TOLERANCE_M)

    exact_res = run_paired_window_rollout(
        nc_path=nc_path,
        model=model,
        device=device,
        requested_hrs=rollout_hrs,
        start_t=start_t,
        seed=seeds[0],
        h0_override_m=None,
        capture_leads=(),
    )
    exact_by_lead = {r['lead_hr']: r for r in exact_res['lead_rows']}

    raw_rows = []
    for lead_h, r in sorted(exact_by_lead.items()):
        raw_rows.append({
            'noise_sigma_cm': 0.0,
            'seed': 0,
            'lead_hr': lead_h,
            'model_rmse_cm': r['model_rmse_cm'],
            'exact_rmse_cm': r['model_rmse_cm'],
            'delta_rmse_cm': 0.0,
            'model_mae_cm': r['model_mae_cm'],
            'model_bias_cm': r['model_bias_cm'],
        })

    for sigma_cm in noise_levels_cm:
        sigma_m = sigma_cm / 100.0
        for s in seeds:
            rng = np.random.default_rng(s)
            h0_pert = h0_ref.copy()
            noise = rng.normal(loc=0.0, scale=sigma_m, size=int(valid_t0.sum())).astype(np.float32)
            h0_pert[valid_t0] = h0_pert[valid_t0] + noise

            pert_res = run_paired_window_rollout(
                nc_path=nc_path,
                model=model,
                device=device,
                requested_hrs=rollout_hrs,
                start_t=start_t,
                seed=s,
                h0_override_m=h0_pert,
                capture_leads=(),
            )
            for r in pert_res['lead_rows']:
                lh = r['lead_hr']
                ex_rmse = exact_by_lead[lh]['model_rmse_cm']
                raw_rows.append({
                    'noise_sigma_cm': float(sigma_cm),
                    'seed': int(s),
                    'lead_hr': int(lh),
                    'model_rmse_cm': float(r['model_rmse_cm']),
                    'exact_rmse_cm': float(ex_rmse),
                    'delta_rmse_cm': float(r['model_rmse_cm'] - ex_rmse),
                    'model_mae_cm': float(r['model_mae_cm']),
                    'model_bias_cm': float(r['model_bias_cm']),
                })

    df_sens = pd.DataFrame(raw_rows)
    agg_rows = []
    for (sigma_cm, lead_h), grp in df_sens.groupby(['noise_sigma_cm', 'lead_hr']):
        agg_rows.append({
            'noise_sigma_cm': float(sigma_cm),
            'lead_hr': int(lead_h),
            'n_seeds': int(len(grp)),
            'exact_rmse_cm': float(grp['exact_rmse_cm'].iloc[0]),
            'mean_rmse_cm': float(grp['model_rmse_cm'].mean()),
            'sd_rmse_cm': float(grp['model_rmse_cm'].std(ddof=1)) if len(grp) > 1 else 0.0,
            'mean_delta_rmse_cm': float(grp['delta_rmse_cm'].mean()),
            'sd_delta_rmse_cm': float(grp['delta_rmse_cm'].std(ddof=1)) if len(grp) > 1 else 0.0,
            'min_delta_rmse_cm': float(grp['delta_rmse_cm'].min()),
            'max_delta_rmse_cm': float(grp['delta_rmse_cm'].max()),
        })

    return agg_rows, raw_rows


def _save_paired_24h_figure(
    snap_24: dict,
    patch_attrs: dict,
    split_label: str,
    storm_label: str,
    out_path: Path,
) -> None:
    """Saves 4-panel paired +24h comparison map (Reference, Model, Model Error, Persistence Error)."""
    valid_mask = snap_24['valid_mask']
    ref_cm = np.ma.masked_where(~valid_mask, snap_24['ref_m'] * 100.0)
    pred_cm = np.ma.masked_where(~valid_mask, snap_24['pred_m'] * 100.0)
    err_mod_cm = np.ma.masked_where(~valid_mask, (snap_24['pred_m'] - snap_24['ref_m']) * 100.0)
    err_pers_cm = np.ma.masked_where(~valid_mask, (snap_24['pers_m'] - snap_24['ref_m']) * 100.0)

    c_lat = float(patch_attrs['center_lat'])
    c_lon = float(patch_attrs['center_lon'])
    span = float(patch_attrs['span_deg'])
    extent = [c_lon - 0.5 * span, c_lon + 0.5 * span, c_lat - 0.5 * span, c_lat + 0.5 * span]
    lat_1d = np.linspace(extent[2], extent[3], snap_24['topo_m'].shape[0])
    lon_1d = np.linspace(extent[0], extent[1], snap_24['topo_m'].shape[1])

    val_min = min(float(ref_cm.min()), float(pred_cm.min()))
    val_max = max(float(ref_cm.max()), float(pred_cm.max()))
    err_lim = max(float(np.max(np.abs(err_mod_cm))), float(np.max(np.abs(err_pers_cm))), 1.0)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), constrained_layout=True)

    panels = [
        (axes[0, 0], ref_cm, f"Reference GESTOFS ADCIRC zeta (cm)\n+24h ({snap_24['valid_time_utc']})", 'viridis', val_min, val_max),
        (axes[0, 1], pred_cm, f"RecurrentSurgeUNet Prediction (cm)\n+24h | RMSE={snap_24['model_rmse_cm']:.2f} cm, Bias={snap_24['model_bias_cm']:+.2f} cm", 'viridis', val_min, val_max),
        (axes[1, 0], err_mod_cm, f"Model Signed Error: Pred - Ref (cm)\nRMSE={snap_24['model_rmse_cm']:.2f} cm", 'RdBu_r', -err_lim, err_lim),
        (axes[1, 1], err_pers_cm, f"Persistence Signed Error: Init - Ref (cm)\nRMSE={snap_24['persistence_rmse_cm']:.2f} cm, Bias={snap_24['persistence_bias_cm']:+.2f} cm", 'RdBu_r', -err_lim, err_lim),
    ]

    for ax, arr, title, cmap_name, vmin, vmax in panels:
        ax.set_facecolor('#d9d9d9')
        im = ax.imshow(arr, origin='lower', extent=extent, cmap=cmap_name, vmin=vmin, vmax=vmax)
        ax.contour(lon_1d, lat_1d, snap_24['topo_m'], levels=[0.0], colors='black', linewidths=0.8)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel('Longitude (deg E)')
        ax.set_ylabel('Latitude (deg N)')
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label('cm')

    fig.suptitle(
        f"Paired +24h Elevation Comparison | {storm_label} ({patch_attrs['patch_id']}) | Split: {split_label}\n"
        f"Note: Single-storm cohort (N=1); best case == worst case. Dry land & intertidal dry cells masked (grey).",
        fontsize=11.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_multi_horizon_figure(snapshots: dict, patch_attrs: dict, split_label: str, out_path: Path) -> None:
    """Saves 4-horizon (+1h, +6h, +12h, +24h) Reference vs Model vs Model Error vs Persistence Error grid."""
    leads = [h for h in (1, 6, 12, 24) if h in snapshots]
    if not leads:
        return

    c_lat = float(patch_attrs['center_lat'])
    c_lon = float(patch_attrs['center_lon'])
    span = float(patch_attrs['span_deg'])
    extent = [c_lon - 0.5 * span, c_lon + 0.5 * span, c_lat - 0.5 * span, c_lat + 0.5 * span]

    all_vals = []
    all_errs = []
    for h in leads:
        s = snapshots[h]
        m = s['valid_mask']
        all_vals.extend([s['ref_m'][m] * 100.0, s['pred_m'][m] * 100.0])
        all_errs.extend([np.abs(s['pred_m'][m] - s['ref_m'][m]) * 100.0, np.abs(s['pers_m'][m] - s['ref_m'][m]) * 100.0])

    vmin = min(float(np.min(v)) for v in all_vals)
    vmax = max(float(np.max(v)) for v in all_vals)
    emax = max(float(np.max(e)) for e in all_errs)

    fig, axes = plt.subplots(len(leads), 4, figsize=(18, 4.0 * len(leads)), constrained_layout=True)
    if len(leads) == 1:
        axes = axes[None, :]

    for r_i, h in enumerate(leads):
        s = snapshots[h]
        m = s['valid_mask']
        ref_cm = np.ma.masked_where(~m, s['ref_m'] * 100.0)
        pred_cm = np.ma.masked_where(~m, s['pred_m'] * 100.0)
        err_m_cm = np.ma.masked_where(~m, np.abs(s['pred_m'] - s['ref_m']) * 100.0)
        err_p_cm = np.ma.masked_where(~m, np.abs(s['pers_m'] - s['ref_m']) * 100.0)

        cols = [
            (ref_cm, f"+{h}h Ref ADCIRC (cm)\n{s['valid_time_utc']}", 'viridis', vmin, vmax),
            (pred_cm, f"+{h}h Model Pred (cm)", 'viridis', vmin, vmax),
            (err_m_cm, f"+{h}h |Model Err| (cm)\nRMSE={s['model_rmse_cm']:.2f} cm", 'magma', 0.0, emax),
            (err_p_cm, f"+{h}h |Persist Err| (cm)\nRMSE={s['persistence_rmse_cm']:.2f} cm", 'magma', 0.0, emax),
        ]
        for c_i, (arr, ttl, cmap_n, cmin, cmax) in enumerate(cols):
            axes[r_i, c_i].set_facecolor('#d9d9d9')
            im = axes[r_i, c_i].imshow(arr, origin='lower', extent=extent, cmap=cmap_n, vmin=cmin, vmax=cmax)
            axes[r_i, c_i].set_title(ttl, fontsize=9.5)
            plt.colorbar(im, ax=axes[r_i, c_i], fraction=0.046, pad=0.03)

    fig.suptitle(f"Multi-Horizon Elevation Rollout (+1h to +24h) | {patch_attrs['patch_id']} | Split: {split_label}", fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_lead_evolution_figure(lead_rows: list[dict], split_label: str, out_path: Path) -> None:
    """Saves hourly Model vs Persistence RMSE, MAE, and Signed Bias evolution plot."""
    df = pd.DataFrame(lead_rows).groupby('lead_hr', as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True, constrained_layout=True)

    pairs = [
        ('model_rmse_cm', 'persistence_rmse_cm', 'RMSE (cm)', 'Root Mean Square Error'),
        ('model_mae_cm', 'persistence_mae_cm', 'MAE (cm)', 'Mean Absolute Error'),
        ('model_bias_cm', 'persistence_bias_cm', 'Signed Bias (cm)', 'Signed Mean Error (Pred - Ref)'),
    ]
    for ax, (mc, pc, ylabel, title) in zip(axes, pairs):
        ax.plot(df['lead_hr'], df[mc], label='Model', color='#1f77b4', linewidth=2.0)
        ax.plot(df['lead_hr'], df[pc], label='Persistence (init state)', color='#d62728', linestyle='--', linewidth=1.8)
        for tidal_h in (12.42, 24.0, 48.0, 72.0):
            if tidal_h <= df['lead_hr'].max():
                ax.axvline(tidal_h, color='#888888', linestyle=':', linewidth=1.0, alpha=0.7)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=9)

    axes[-1].set_xlabel('Lead Time (hours)')
    fig.suptitle(
        f"Mean error by lead (+1h..+{int(df['lead_hr'].max())}h) | {split_label}",
        fontsize=11.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_sensitivity_figure(sens_agg_rows: list[dict], out_path: Path) -> None:
    """Saves P1 initial-state elevation perturbation sensitivity figure (0, 5, 10 cm SD)."""
    df = pd.DataFrame(sens_agg_rows)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.5), sharex=True, constrained_layout=True)

    styles = {
        0.0: ('Exact h0 (0 cm)', '#2ca02c', '-'),
        5.0: ('Perturbed h0 (sigma=5 cm, 5 seeds)', '#1f77b4', '-'),
        10.0: ('Perturbed h0 (sigma=10 cm, 5 seeds)', '#ff7f0e', '-'),
    }

    for sigma, (lbl, col, ls) in styles.items():
        sub = df[df['noise_sigma_cm'] == sigma].sort_values('lead_hr')
        if sub.empty:
            continue
        axes[0].plot(sub['lead_hr'], sub['mean_rmse_cm'], label=lbl, color=col, linestyle=ls, linewidth=2.0)
        if sigma > 0:
            axes[0].fill_between(
                sub['lead_hr'],
                sub['mean_rmse_cm'] - sub['sd_rmse_cm'],
                sub['mean_rmse_cm'] + sub['sd_rmse_cm'],
                color=col,
                alpha=0.18,
            )
            axes[1].plot(sub['lead_hr'], sub['mean_delta_rmse_cm'], label=f"{lbl} (mean +/- SD)", color=col, linewidth=2.0)
            axes[1].fill_between(
                sub['lead_hr'],
                sub['mean_delta_rmse_cm'] - sub['sd_delta_rmse_cm'],
                sub['mean_delta_rmse_cm'] + sub['sd_delta_rmse_cm'],
                color=col,
                alpha=0.18,
            )

    axes[0].set_ylabel('Model RMSE (cm)')
    axes[0].set_title('Rollout RMSE Under Initial Elevation Perturbation (Velocities & Forcing Fixed)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].axhline(0.0, color='black', linewidth=0.9, linestyle='--')
    axes[1].set_ylabel('Delta RMSE vs Exact (cm)')
    axes[1].set_xlabel('Lead Time (hours)')
    axes[1].set_title('Paired Change in RMSE (Perturbed - Exact)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.suptitle("P1 Controlled Initial-State Perturbation Sensitivity (structured_surge_20230112.nc, N=1)", fontsize=11.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _gather_env_git_hardware(repo_root: Path) -> dict:
    """Collects git commit, working-tree dirty diff, Python/PyTorch versions, and CPU/GPU specs."""
    def _git(cmd_args: list[str]) -> str:
        try:
            res = subprocess.run(['git', '-C', str(repo_root)] + cmd_args, capture_output=True, text=True, check=False)
            return res.stdout.strip()
        except Exception:
            return ''

    commit_hash = _git(['rev-parse', 'HEAD'])
    remote_url = re.sub(r'(https?://)[^/]+@', r'\1', _git(['remote', 'get-url', 'origin'])).split('?')[0]
    status_short = _git(['status', '--short', '--branch'])
    diff_stat = _git(['diff', '--stat'])

    gpu_info = {'cuda_available': torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update({
            'device_name': torch.cuda.get_device_name(0),
            'total_vram_mib': round(props.total_memory / (1024.0 ** 2), 2),
            'bf16_supported': bool(torch.cuda.is_bf16_supported()),
        })

    return {
        'repo_root': str(repo_root),
        'git_remote_origin': remote_url,
        'git_head_commit': commit_hash,
        'git_status': status_short,
        'git_diff_stat': diff_stat,
        'python_version': sys.version.split()[0],
        'platform': platform.platform(),
        'pytorch_version': torch.__version__,
        'hardware': gpu_info,
    }


def _inventory_all_checkpoints_and_data(tensor_dir=TRAINING_TENSORS_DIR) -> dict:
    """Inventories all local checkpoints, training logs, structured tensors, raw files, and synthetic forecast demos."""
    ckpts = []
    for p in sorted(CHECKPOINTS_DIR.glob('*.pt')):
        ckpts.append(audit_checkpoint(p))

    logs = sorted(str(p) for p in DATA_DIR.rglob('*.log'))
    tensors = []
    for p in sorted(tensor_dir.glob('structured_surge_*.nc')):
        with xr.open_dataset(p, engine='h5netcdf') as ds:
            t_vals = pd.to_datetime(ds['time'].values)
            tensors.append({
                'path': str(p),
                'name': p.name,
                'sha256': compute_sha256(p),
                'size_bytes': int(p.stat().st_size),
                'dims': dict(ds.sizes),
                'vars': list(ds.data_vars),
                'attrs': {k: (v.item() if hasattr(v, 'item') else v) for k, v in ds.attrs.items()},
                't_start_utc': t_vals[0].strftime('%Y-%m-%dT%H:%M:%SZ'),
                't_end_utc': t_vals[-1].strftime('%Y-%m-%dT%H:%M:%SZ'),
            })

    synth_forecasts = []
    for p in sorted(FORECASTS_DIR.glob('*.nc')):
        with xr.open_dataset(p, engine='h5netcdf') as ds:
            synth_forecasts.append({
                'name': p.name,
                'meteo_source': ds.attrs.get('meteo_source'),
                'ocean_init_source': ds.attrs.get('ocean_init_source'),
                'checkpoint': ds.attrs.get('checkpoint'),
                'excluded_from_accuracy_benchmark': True,
            })

    return {
        'checkpoints': ckpts,
        'training_logs_found': logs,
        'structured_tensors': tensors,
        'synthetic_forecast_demos': synth_forecasts,
    }


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    cols = fieldnames or list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _format_report_md(manifest: dict, summary_rows: list[dict], runtime_summary: dict | None, sens_agg: list[dict] | None) -> str:
    """Generate claims only from the current run, including strict refusals."""
    env = manifest['environment']
    audit = manifest['primary_checkpoint_audit']
    load = manifest['checkpoint_load']
    split = manifest['split_counts']
    lines = [
        '# STORM-GRID paired evaluation',
        '',
        f"Generated {manifest['generated_utc']} from revision `{env['git_head_commit']}`.",
        f"Mode `{manifest['mode']}` on `{manifest['split_requested']}` with origin {manifest['start_t']}.",
        f"Checkpoint `{audit['name']}` has input shape {audit['in_conv_shape']} and SHA-256 `{audit['sha256']}`.",
        f"Load status `{load['status']}`. Weight mode `{load.get('weight_mode','unavailable')}`.",
        f"File counts are {split['train_files']} train, {split['val_files']} validation and {split['test_files']} test.",
        '',
    ]
    if manifest['split_requested'] != 'val':
        lines.append('Exploratory training-split comparison. No held-out skill can be inferred.')
    for blocker in manifest['blockers']:
        lines.append(f"- `{blocker['code']}` {blocker['detail']}")
    lines.append('')

    if summary_rows:
        lines.extend([
            "## Paired elevation errors in centimetres",
            "",
            "| Lead (h) | Cohort | Storms / Windows | Valid Ocean Cells (Excluded) | Model RMSE (cm) | Persist RMSE (cm) | Rel RMSE Red (%) | Model MAE (cm) | Persist MAE (cm) | Model Bias (cm) | Persist Bias (cm) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in summary_rows:
            rel_s = f"{r['rel_rmse_reduction_pct']:+.2f}%" if np.isfinite(r['rel_rmse_reduction_pct']) else "undefined"
            lines.append(
                f"| +{r['lead_hr']}h | {r['cohort']} | {r['n_storms']} / {r['n_windows']} | "
                f"{int(round(r['mean_valid_ocean_cells']))} ({int(round(r['mean_excluded_ocean_cells']))}) | "
                f"{r['model_rmse_cm']:.2f} | {r['persistence_rmse_cm']:.2f} | {rel_s} | "
                f"{r['model_mae_cm']:.2f} | {r['persistence_mae_cm']:.2f} | "
                f"{r['model_bias_cm']:+.2f} | {r['persistence_bias_cm']:+.2f} |"
            )
    if runtime_summary:
        lines.extend([
            "## Runtime and peak GPU memory",
            "",
            f"- **Device / Dtype / Shape:** `{runtime_summary['device']}` | `{runtime_summary['dtype']}` | `{runtime_summary['input_shape']}`",
            f"- **Protocol:** `{runtime_summary['warmup_repeats']}` warmups + `{runtime_summary['timed_repeats']}` timed repeats (CUDA synchronized before/after; I/O, plotting, and network excluded)",
            f"- **Latency:** Median **`{runtime_summary['median_s']:.4f} s`** | p95 **`{runtime_summary['p95_s']:.4f} s`** | Mean `{runtime_summary['mean_s']:.4f} s` ± `{runtime_summary['std_s']:.4f} s`",
            f"- **Peak Allocated GPU Memory:** **`{runtime_summary['peak_allocated_gpu_mib']:.2f} MiB`**",
            "",
        ])

    if sens_agg:
        df_s = pd.DataFrame(sens_agg)
        lines.extend([
            "## 5. P1 Extensions: Initial-State Perturbation Sensitivity, Ablation Plan & Bootstrap",
            "",
            "- **Controlled Initial-State Elevation Sensitivity (5 seeds per level, fixed velocities/forcing/weights; NOT sensor assimilation / DiffDA):**",
            "",
            "| Noise SD | Lead (h) | Exact RMSE (cm) | Perturbed Mean +/- SD (cm) | Paired Delta RMSE Mean +/- SD (cm) |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ])
        for sigma in (5.0, 10.0):
            for lh in (1, 6, 12, 24):
                row = df_s[(df_s['noise_sigma_cm'] == sigma) & (df_s['lead_hr'] == lh)]
                if not row.empty:
                    r0 = row.iloc[0]
                    lines.append(
                        f"| {sigma:.0f} cm | +{lh}h | {r0['exact_rmse_cm']:.2f} | "
                        f"{r0['mean_rmse_cm']:.2f} +/- {r0['sd_rmse_cm']:.2f} | "
                        f"{r0['mean_delta_rmse_cm']:+.2f} +/- {r0['sd_delta_rmse_cm']:.2f} |"
                    )
    lines += ['', '## Evidence', '',
              'Per-window errors and cell counts are in `metrics.csv`. Storm-weighted summaries are in `summary.csv`.',
              'See `manifest.json` for provenance, split checks, bootstrap availability and commands.']
    return "\n".join(lines) + "\n"


def run_benchmark_cli(args) -> int:
    """Orchestrates --benchmark execution for --split val, --split in-sample-exploratory, or --all-windows Phase 1/2 mode."""
    mode = getattr(args, 'mode', 'direct')
    if mode == 'residual' and (args.run_runtime or args.all_windows):
        raise SystemExit('Use paired --benchmark --mode residual --start-t 36 or later for residual evaluation')
    if getattr(args, 'all_windows', False):
        if Path(getattr(args, 'tensor_dir', TRAINING_TENSORS_DIR)).resolve() != TRAINING_TENSORS_DIR.resolve():
            raise SystemExit('The historical Odisha report only supports its original tensor directory')
        if args.split != 'in-sample-exploratory':
            raise SystemExit('The Odisha all-windows report is exploratory only')
        from phase1_phase2_eval import run_phase1_phase2_cli
        return run_phase1_phase2_cli(args)

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.output_dir) if args.output_dir else (DATA_DIR / 'benchmarks' / f"eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else (CHECKPOINTS_DIR / 'surge_unet_weights_epoch_10.pt')
    tensor_dir = getattr(args, 'tensor_dir', TRAINING_TENSORS_DIR)
    tensor_files = sorted(tensor_dir.glob('structured_surge_*.nc'))
    train_files, val_files, test_files, split_meta = split_by_canonical_storm_id(tensor_files)
    split_overlap = check_split_storm_overlap(train_files, val_files, test_paths=test_files)

    env_info = _gather_env_git_hardware(repo_root)
    inventory = _inventory_all_checkpoints_and_data(tensor_dir)
    ckpt_audit = audit_checkpoint(ckpt_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3, mode=mode).to(device)

    cmd_unit = f"{sys.executable} -m unittest discover -s {repo_root / 'ai_engine' / 'tests'} -v"
    horizons = ' '.join(map(str, args.extended_horizons))
    cmd_val = (
        f"{sys.executable} {repo_root / 'ai_engine' / 'eval_rollout.py'} --benchmark --mode {mode} --split val "
        f"--tensor-dir {tensor_dir} --checkpoint {ckpt_path} --start-t {args.start_t} --seed {args.seed} --hours {args.hours} --extended-horizons {horizons} "
        f"--output-dir {out_dir / 'val_strict_audit' if args.split != 'val' else out_dir}"
    )
    cmd_exp = (
        f"{sys.executable} {repo_root/'ai_engine'/'eval_rollout.py'} --benchmark --split in-sample-exploratory "
        f"--tensor-dir {tensor_dir} --checkpoint {ckpt_path} --start-t {args.start_t} --seed {args.seed} "
        f"--mode {mode} --hours {args.hours} --extended-horizons {horizons} "
        + ('--allow-adapted-14to19 ' if args.allow_adapted_14to19 else '')
        + ('--run-runtime ' if args.run_runtime else '') + ('--run-sensitivity ' if args.run_sensitivity else '')
        + f"--output-dir {out_dir/'replay'}"
    )

    blockers = []
    if split_overlap['has_storm_leakage'] or split_overlap['unresolved_files']:
        blockers.append({'code':'UNSAFE_SPLIT', 'detail':'Unresolved or overlapping storm groups.'})
    if args.split == 'val' and (args.allow_adapted_14to19 or not ckpt_audit.get('spec')):
        blockers.append({'code':'UNVERIFIED_TRAINING_SPLIT', 'detail':'Validation requires a versioned native checkpoint.'})
    if args.split == 'val' and ckpt_audit.get('spec'):
        path = ckpt_path.parent / 'train_manifest.json'
        training = json.loads(path.read_text()) if path.exists() else {}
        if (training.get('checkpoint_sha256', {}).get(ckpt_path.name) != ckpt_audit['sha256']
                or training.get('tensor_sha256') != {p.name: compute_sha256(p) for p in tensor_files}
                or training.get('split_meta') != split_meta
                or sorted(training.get('val_files', [])) != sorted(p.name for p in val_files)
                or training.get('smoke_test') or training.get('warm_start') != 'scratch'):
            blockers.append({'code':'UNVERIFIED_TRAINING_SPLIT', 'detail':'Check training provenance, splits and hashes.'})
    ckpt_load_info = {}
    try:
        ckpt_load_info = verify_and_load_model(model, ckpt_path, device, allow_adapted_14to19=args.allow_adapted_14to19)
    except CheckpointCompatibilityError as exc:
        ckpt_load_info = {'status': 'refused', 'error': str(exc)}
        blockers.append({'code': 'BLOCKED_CHECKPOINT_INCOMPATIBLE', 'detail': str(exc)})

    if args.split == 'val' and not val_files:
        blockers.append({
            'code': 'BLOCKED_NO_VALIDATION_STORMS',
            'detail': (
                f"split_by_canonical_storm_id over {len(tensor_files)} local tensor(s) returned "
                f"train={len(train_files)}, val={len(val_files)}. Refusing to evaluate training storm as validation."
            ),
        })

    if not tensor_files:
        blockers.append({'code': 'BLOCKED_NO_TENSORS', 'detail': f"No structured_surge_*.nc files in {tensor_dir}."})

    target_files = val_files if args.split == 'val' else train_files
    run_allowed = (len(blockers) == 0) and (len(target_files) > 0) and (ckpt_load_info.get('status') in ('loaded', 'loaded_adapted'))

    all_lead_rows = []
    rollout_audits = []
    best_snap_24 = None
    worst_snap_24 = None
    best_patch = None
    best_storm_lbl = None
    best_multi_snaps = None
    summary_rows = []
    cohort_info = {}
    runtime_summary = None
    runtime_repeats = []
    sens_agg = []
    sens_raw = []

    if run_allowed:
        max_req_hr = max([args.hours] + list(args.extended_horizons))
        for f_path in target_files:
            res = run_paired_window_rollout(
                nc_path=f_path,
                model=model,
                device=device,
                requested_hrs=max_req_hr,
                start_t=args.start_t,
                seed=args.seed,
                capture_leads=(1, 6, 12, 24, 48, 72),
            )
            all_lead_rows.extend(res['lead_rows'])
            rollout_audits.append({
                'file': res['file'],
                'storm_meta': res['storm_meta'],
                'timestamp_audit': {k: v for k, v in res['timestamp_audit'].items() if k != 'timestamps_utc'},
                'static_ocean_only_diag': res['static_ocean_only_diag'],
            })
            if 24 in res['snapshots']:
                snap24 = res['snapshots'][24]
                if best_snap_24 is None or snap24['model_rmse_cm'] < best_snap_24['model_rmse_cm']:
                    best_snap_24 = snap24
                    best_patch = res['patch']
                    best_storm_lbl = res['storm_meta']['canonical_storm_id']
                    best_multi_snaps = res['snapshots']
                if worst_snap_24 is None or snap24['model_rmse_cm'] > worst_snap_24['model_rmse_cm']:
                    worst_snap_24 = snap24

        summary_horizons = tuple(sorted({1, 6, 12, args.hours, *args.extended_horizons}))
        summary_rows, cohort_info = aggregate_storm_equal_summary(
            all_lead_rows,
            primary_horizon=args.hours,
            summary_horizons=summary_horizons,
            seed=args.seed,
        )

        if best_snap_24 is not None:
            _save_paired_24h_figure(
                best_snap_24,
                best_patch,
                split_label=args.split,
                storm_label=best_storm_lbl,
                out_path=fig_dir / 'paired_24h_best_worst_cohort.png',
            )
            _save_multi_horizon_figure(
                best_multi_snaps,
                best_patch,
                split_label=args.split,
                out_path=fig_dir / 'paired_multi_horizon_maps.png',
            )
        if all_lead_rows:
            _save_lead_evolution_figure(all_lead_rows, split_label=f"{args.split} | {mode} | {ckpt_load_info['weight_mode']}",
                                        out_path=fig_dir / 'lead_error_evolution.png')

        if args.run_runtime:
            runtime_summary, runtime_repeats = benchmark_rollout_runtime(
                nc_path=target_files[0],
                model=model,
                device=device,
                rollout_hrs=args.hours,
                start_t=args.start_t,
                warmup_repeats=args.warmup_repeats,
                timed_repeats=args.timed_repeats,
            )

        if args.run_sensitivity:
            sens_agg, sens_raw = run_initial_state_sensitivity(
                nc_path=target_files[0],
                model=model,
                device=device,
                rollout_hrs=args.hours,
                start_t=args.start_t,
            )
            _save_sensitivity_figure(sens_agg, out_path=fig_dir / 'initial_state_sensitivity.png')

    manifest = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'mode': mode, 'tensor_dir': str(tensor_dir),
        'split_requested': args.split,
        'seed': int(args.seed),
        'start_t': int(args.start_t),
        'requested_primary_hours': int(args.hours),
        'requested_extended_hours': list(map(int, args.extended_horizons)),
        'run_executed': bool(run_allowed),
        'blockers': blockers,
        'environment': env_info,
        'primary_checkpoint_audit': ckpt_audit,
        'checkpoint_load': ckpt_load_info,
        'inventory': inventory,
        'split_counts': {'train_files': len(train_files), 'val_files': len(val_files), 'test_files': len(test_files)},
        'split_audit': split_overlap,
        'catalog_collision_audit': audit_global_catalog_collisions(),
        'rollout_audits': rollout_audits,
        'cohort_info': cohort_info,
        'reproduction_commands': {
            'unit_tests': cmd_unit,
            'strict_val_audit': cmd_val,
            'exploratory_full': cmd_exp,
        },
    }

    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str))
    _write_csv(out_dir / 'metrics.csv', all_lead_rows)
    _write_csv(out_dir / 'summary.csv', summary_rows)

    runtime_fields = [
        'row_type', 'repeat_idx', 'warmup_repeats', 'timed_repeats', 'rollout_hrs',
        'sub_steps_total', 'batch_size', 'device', 'dtype', 'input_shape',
        'elapsed_s', 'median_s', 'p95_s', 'mean_s', 'std_s', 'min_s', 'max_s',
        'peak_allocated_gpu_mib',
    ]
    runtime_rows_out = ([runtime_summary] + runtime_repeats) if runtime_summary else []
    _write_csv(out_dir / 'runtime.csv', runtime_rows_out, fieldnames=runtime_fields)

    if sens_agg:
        _write_csv(out_dir / 'sensitivity.csv', sens_agg)
        _write_csv(out_dir / 'sensitivity_per_seed.csv', sens_raw)

    report_text = _format_report_md(manifest, summary_rows, runtime_summary, sens_agg if sens_agg else None)
    (out_dir / 'report.md').write_text(report_text)

    logging.info(f"Benchmark package written to {out_dir} (run_executed={run_allowed}, blockers={len(blockers)})")
    return 0 if run_allowed else 2
