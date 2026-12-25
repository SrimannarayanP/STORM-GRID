"""Verified Bay of Bengal operational ADCIRC + GFS cyclone ingestion and causal 256x256 grid builder."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
import warnings

import eccodes as ec
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import s3fs
import threading
import xarray as xr
from scipy.interpolate import NearestNDInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    DATA_DIR,
    GRID_RES,
    NC_COMP,
    RAW_DIR,
    STD_ATM_PA,
    DomainPatch,
)
from ingestion.global_catalog import GLOBAL_SEED_CATALOG, StormEvent, resolve_canonical_storm_group, split_by_canonical_storm_id
from ingestion.verify_bob_pilot_sources import S3_HTTP_BASE
from train import validate_strict_cyclone_training_files


logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")

BOB_RAW_DIR = DATA_DIR / 'bob_cyclone_raw'
BOB_TENSORS_DIR = DATA_DIR / 'bob_cyclone_tensors'

# Pre-landfall operational cycles so 36h causal harmonic history precedes landfall/peak surge
# inside forecast hours +37..+72 (73 hourly steps total: f000..f072, STOFS indices 5..77).
BOB_CANDIDATE_CYCLES: dict[str, list[tuple[str, str]]] = {
    'NI_fengal_20241130_puducherry': [('20241128', '12'), ('20241128', '00'), ('20241129', '00')],
    'NI_dana_20241024_odisha': [('20241022', '12'), ('20241023', '00'), ('20241022', '00')],
    'NI_remal_20240526_sundarbans': [('20240524', '12'), ('20240525', '00'), ('20240524', '00')],
    'NI_michaung_20231204_andhra': [('20231203', '00'), ('20231203', '12'), ('20231202', '12')],
    'NI_midhili_20231117_barisal': [('20231115', '00'), ('20231115', '12'), ('20231116', '00')],
    'NI_hamoon_20231024_chittagong': [('20231022', '12'), ('20231023', '00'), ('20231022', '00')],
    'NI_mocha_20230514_rakhine': [('20230512', '00'), ('20230512', '12'), ('20230511', '12')],
}

BOB_LON_RANGE = (75.0, 98.0)
BOB_LAT_RANGE = (7.0, 26.0)
DEFAULT_THROUGH_HOUR = 72  # 73 hourly steps: f000..f072
STOFS_FORECAST_OFFSET = 5  # index 5 in 186-step STOFS file == cycle_utc (f000)
MAX_TRI_EDGE_DEG = 0.22


def _make_s3fs() -> s3fs.S3FileSystem:
    return s3fs.S3FileSystem(
        anon=True,
        default_block_size=512 * 1024,
        client_kwargs={'region_name': 'us-east-1', 'endpoint_url': 'https://s3.us-east-1.amazonaws.com'},
        config_kwargs={'connect_timeout': 20, 'read_timeout': 180, 'retries': {'max_attempts': 6, 'mode': 'adaptive'}},
    )


def _make_http_session() -> requests.Session:
    sess = requests.Session()
    retry = Retry(
        total=6,
        connect=6,
        read=6,
        status=6,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(['GET', 'HEAD']),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    sess.mount('https://', adapter)
    sess.mount('http://', adapter)
    return sess


def _catalog_events_by_id() -> dict[str, StormEvent]:
    return {ev.event_id: ev for ev in GLOBAL_SEED_CATALOG}


def _stofs_keys(cycle_date: str, cycle_hh: str) -> dict[str, str]:
    base = f"stofs_2d_glo.{cycle_date}/stofs_2d_glo.t{cycle_hh}z.fields"
    return {
        'cwl': f"{base}.cwl.nc",
        'vel': f"{base}.cwl.vel.nc",
        'htp': f"{base}.htp.nc",
        'swl': f"{base}.swl.nc",
    }


def _gfs_url(cycle_date: str, cycle_hh: str, lead_hr: int) -> str:
    return (
        f"https://s3.us-east-1.amazonaws.com/noaa-gfs-bdp-pds/"
        f"gfs.{cycle_date}/{cycle_hh}/atmos/gfs.t{cycle_hh}z.pgrb2.0p25.f{lead_hr:03d}"
    )


def _check_s3_head(session: requests.Session, key: str, timeout: int = 8) -> dict:
    url = f"{S3_HTTP_BASE}/{key}"
    try:
        r = session.head(url, timeout=timeout)
        return {'url': url, 'http_status': int(r.status_code), 'ok': r.status_code == 200, 'bytes': int(r.headers.get('Content-Length', 0)) if r.ok else None}
    except Exception as exc:
        return {'url': url, 'http_status': None, 'ok': False, 'error': f"{type(exc).__name__}: {exc}"}


def _parse_gfs_idx_ranges(session: requests.Session, url: str, cycle_date: str, cycle_hh: str, timeout: int = 20) -> dict[str, tuple[int, int]]:
    r = session.get(url + '.idx', timeout=timeout)
    r.raise_for_status()
    lines = r.text.splitlines()
    tag = f":d={cycle_date}{cycle_hh}:"
    targets = {
        'PRMSL:mean sea level': 'msl',
        'UGRD:10 m above ground': 'wind_u',
        'VGRD:10 m above ground': 'wind_v',
    }
    ranges: dict[str, tuple[int, int]] = {}
    for field_pat, short_name in targets.items():
        matches = [idx for idx, ln in enumerate(lines) if (tag in ln and f":{field_pat}:" in ln)]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 match for {tag}{field_pat} in {url}.idx, got {len(matches)}")
        i = matches[0]
        lo = int(lines[i].split(':')[1])
        hi = (int(lines[i + 1].split(':')[1]) - 1) if (i + 1 < len(lines)) else -1
        if hi <= lo:
            raise ValueError(f"Invalid byte range [{lo}, {hi}] for {field_pat} in {url}.idx")
        ranges[short_name] = (lo, hi)
    return ranges


def probe_candidate_cycles(output_json: Path | None = None, timeout: int = 8) -> dict:
    """Probes pre-landfall STOFS-2D-Global and GFS cycle availability for the 7 Bay of Bengal cyclones."""
    events_map = _catalog_events_by_id()
    session = requests.Session()
    results = []
    selected: dict[str, dict] = {}

    for eid, candidates in BOB_CANDIDATE_CYCLES.items():
        ev = events_map[eid]
        cand_reports = []
        chosen = None
        for c_date, c_hh in candidates:
            keys = _stofs_keys(c_date, c_hh)
            stofs_checks = {k: _check_s3_head(session, s3_key, timeout=timeout) for k, s3_key in keys.items()}
            gfs_checks = {}
            for lead in (0, 36, DEFAULT_THROUGH_HOUR):
                u = _gfs_url(c_date, c_hh, lead)
                try:
                    rng = _parse_gfs_idx_ranges(session, u, c_date, c_hh, timeout=timeout)
                    gfs_checks[f"f{lead:03d}"] = {'ok': True, 'fields': {k: list(v) for k, v in rng.items()}}
                except Exception as exc:
                    gfs_checks[f"f{lead:03d}"] = {'ok': False, 'error': f"{type(exc).__name__}: {exc}"}

            all_ok = all(v['ok'] for v in stofs_checks.values()) and all(v['ok'] for v in gfs_checks.values())
            entry = {
                'cycle_date': c_date,
                'cycle_hh': c_hh,
                'cycle_utc': f"{c_date[:4]}-{c_date[4:6]}-{c_date[6:8]}T{c_hh}:00:00Z",
                'all_verified': bool(all_ok),
                'stofs': stofs_checks,
                'gfs_endpoints': gfs_checks,
            }
            cand_reports.append(entry)
            if all_ok and chosen is None:
                chosen = entry

        if chosen is not None:
            selected[eid] = {
                'event_id': eid,
                'storm_name': ev.storm_name,
                'cycle_date': chosen['cycle_date'],
                'cycle_hh': chosen['cycle_hh'],
                'cycle_utc': chosen['cycle_utc'],
            }
        results.append({
            'event_id': eid,
            'storm_name': ev.storm_name,
            'center_lat': ev.patch.center_lat,
            'center_lon': ev.patch.center_lon,
            'selected_cycle': chosen['cycle_utc'] if chosen else None,
            'candidates': cand_reports,
        })
        logging.info(f"[probe] {eid}: selected={chosen['cycle_utc'] if chosen else 'NONE'}")

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'through_hour': DEFAULT_THROUGH_HOUR,
        'n_target_cyclones': len(BOB_CANDIDATE_CYCLES),
        'n_verified_cyclones': len(selected),
        'selected_cycles': selected,
        'details': results,
    }
    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2))
    return report


def _ensure_bob_mesh_cache(fs: s3fs.S3FileSystem, cwl_key: str, raw_dir: Path) -> Path:
    """Streams x, y, depth chunk-by-chunk from one STOFS CWL file and caches all Bay of Bengal nodes."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with fs.open('noaa-gestofs-pds/' + cwl_key, 'rb', block_size=262144, cache_type='readahead') as f:
        with xr.open_dataset(f, engine='h5netcdf', drop_variables=['nvel', 'nope', 'nbou', 'element'], create_default_indexes=False) as ds:
            n_nodes = int(ds['x'].size)
            cache_path = raw_dir / f"mesh_bob_{n_nodes}.npz"
            if cache_path.exists():
                return cache_path

            if ds['x'].attrs.get('units') != 'degrees_east' or ds['y'].attrs.get('units') != 'degrees_north':
                raise ValueError('Unexpected STOFS coordinate units')
            depth_attrs = dict(ds['depth'].attrs)
            if depth_attrs.get('units') != 'm' or 'depth' not in str(depth_attrs).lower():
                raise ValueError(f"Unexpected depth metadata: {depth_attrs}")

            chunk_size = int(ds['zeta'].encoding['chunksizes'][1])
            idx_parts, x_parts, y_parts, depth_parts, chunk_parts = [], [], [], [], []
            logging.info(f"Building BoB mesh cache from {cwl_key} (n_nodes={n_nodes}, chunk_size={chunk_size})...")
            for cid, start in enumerate(range(0, n_nodes, chunk_size)):
                end = min(start + chunk_size, n_nodes)
                xv = ds['x'].isel(node=slice(start, end)).values.astype(np.float64)
                yv = ds['y'].isel(node=slice(start, end)).values.astype(np.float64)
                # Normalize longitude into [-180, 180)
                xv = ((xv + 180.0) % 360.0) - 180.0
                mask = (
                    (xv >= BOB_LON_RANGE[0]) & (xv <= BOB_LON_RANGE[1])
                    & (yv >= BOB_LAT_RANGE[0]) & (yv <= BOB_LAT_RANGE[1])
                )
                if np.any(mask):
                    local_i = np.flatnonzero(mask)
                    dv = ds['depth'].isel(node=slice(start, end)).values[local_i].astype(np.float32)
                    idx_parts.append((start + local_i).astype(np.int64))
                    x_parts.append(xv[local_i])
                    y_parts.append(yv[local_i])
                    depth_parts.append(dv)
                    chunk_parts.append(np.full(len(local_i), cid, dtype=np.int32))
                if (cid + 1) % 5 == 0 or end == n_nodes:
                    logging.info(f"  scanned mesh chunk {cid + 1} / {(n_nodes + chunk_size - 1) // chunk_size}")

            np.savez_compressed(
                cache_path,
                n_nodes=np.array([n_nodes], dtype=np.int64),
                chunk_size=np.array([chunk_size], dtype=np.int64),
                node_idx=np.concatenate(idx_parts),
                x=np.concatenate(x_parts),
                y=np.concatenate(y_parts),
                depth=np.concatenate(depth_parts),
                chunk_id=np.concatenate(chunk_parts),
                depth_attrs_json=np.array([json.dumps(depth_attrs)]),
            )
            logging.info(f"Cached {int(sum(len(p) for p in idx_parts))} BoB nodes -> {cache_path.name}")
            return cache_path


def select_patch_and_chunks(ev: StormEvent, mesh_cache: Path, max_chunks: int = 5) -> dict:
    """
    Selects regional ADCIRC nodes within patch + 0.25 deg buffer, pruning stray chunks (<25 nodes)
    and narrowing span_deg from 4.0 -> 2.0 centered on coastal shelf if >max_chunks would be touched.
    """
    m = np.load(mesh_cache)
    n_nodes = int(m['n_nodes'][0])
    chunk_size = int(m['chunk_size'][0])
    node_idx = m['node_idx']
    mx = m['x']
    my = m['y']
    mdepth = m['depth']
    mchunk = m['chunk_id']

    def _eval_patch(patch: DomainPatch) -> dict:
        buf = 0.25
        in_box = (
            (mx >= patch.lon_min - buf) & (mx <= patch.lon_max + buf)
            & (my >= patch.lat_min - buf) & (my <= patch.lat_max + buf)
        )
        sel = np.flatnonzero(in_box)
        if len(sel) < 500:
            return {'ok': False, 'patch': patch, 'reason': f'too_few_nodes ({len(sel)})'}
        cids, counts = np.unique(mchunk[sel], return_counts=True)
        keep_cids = set(int(c) for c, cnt in zip(cids, counts) if cnt >= 25)
        keep = sel[np.isin(mchunk[sel], list(keep_cids))]
        if len(keep) < 500:
            return {'ok': False, 'patch': patch, 'reason': f'too_few_after_chunk_prune ({len(keep)})'}
        d_sel = mdepth[keep]
        n_shelf = int(np.sum((d_sel > 0.0) & (d_sel < 40.0)))
        if n_shelf < 50:
            return {'ok': False, 'patch': patch, 'reason': f'insufficient_coastal_shelf ({n_shelf})'}
        return {
            'ok': True,
            'patch': patch,
            'n_nodes_global': n_nodes,
            'chunk_size': chunk_size,
            'active_chunks': sorted(keep_cids),
            'global_idx': node_idx[keep],
            'x': mx[keep],
            'y': my[keep],
            'depth': d_sel,
            'chunk_id': mchunk[keep],
            'n_shelf': n_shelf,
            'depth_attrs': json.loads(str(m['depth_attrs_json'][0])),
        }

    p4 = _eval_patch(ev.patch)
    if p4['ok'] and len(p4['active_chunks']) <= max_chunks:
        return p4

    # Try narrowing span_deg to 2.0 deg around the storm center (or coastal shelf centroid if needed)
    candidates_2deg = [DomainPatch(ev.patch.patch_id, ev.patch.center_lat, ev.patch.center_lon, span_deg=2.0, resolution=GRID_RES)]
    shelf_mask = (
        (mx >= ev.patch.lon_min) & (mx <= ev.patch.lon_max)
        & (my >= ev.patch.lat_min) & (my <= ev.patch.lat_max)
        & (mdepth > 0.0) & (mdepth < 40.0)
    )
    if np.any(shelf_mask):
        candidates_2deg.append(
            DomainPatch(
                ev.patch.patch_id,
                round(float(np.median(my[shelf_mask])), 3),
                round(float(np.median(mx[shelf_mask])), 3),
                span_deg=2.0,
                resolution=GRID_RES,
            )
        )
    best_2 = None
    for p2 in candidates_2deg:
        r2 = _eval_patch(p2)
        if r2['ok']:
            if best_2 is None or len(r2['active_chunks']) < len(best_2['active_chunks']):
                best_2 = r2
    if best_2 is not None and (not p4['ok'] or len(best_2['active_chunks']) <= len(p4['active_chunks'])):
        return best_2
    if p4['ok']:
        return p4
    raise ValueError(f"Failed regional mesh selection for {ev.event_id}: {p4.get('reason')}")


def _stream_adcirc_chunks(
    s3_key: str,
    var_names: tuple[str, ...],
    t_indices: np.ndarray,
    sel_info: dict,
    times_expected: np.ndarray,
    batch_hours: int = 12,
    verify_coords: bool = True,
) -> dict[str, np.ndarray]:
    """Streams one STOFS NetCDF field variable(s) reading only active chunks in 12h batches."""
    chunk_size = sel_info['chunk_size']
    n_nodes_global = sel_info['n_nodes_global']
    active_chunks = sel_info['active_chunks']
    g_idx = sel_info['global_idx']
    c_ids = sel_info['chunk_id']
    n_reg = len(g_idx)
    n_t = len(t_indices)

    out = {vn: np.full((n_t, n_reg), np.nan, dtype=np.float32) for vn in var_names}
    t_start = int(t_indices[0])
    t_end = int(t_indices[-1]) + 1
    if not np.array_equal(t_indices, np.arange(t_start, t_end)):
        raise ValueError("Expected contiguous hourly STOFS slice")

    def _read_chunk(cid: int):
        c_start = cid * chunk_size
        c_end = min((cid + 1) * chunk_size, n_nodes_global)
        pos_mask = (c_ids == cid)
        reg_pos = np.flatnonzero(pos_mask)
        local_idx = (g_idx[pos_mask] - c_start).astype(np.int64)

        fs = _make_s3fs()
        with fs.open('noaa-gestofs-pds/' + s3_key, 'rb', block_size=512 * 1024, cache_type='blockcache') as f:
            with xr.open_dataset(f, engine='h5netcdf', drop_variables=['nvel', 'nope', 'nbou', 'element'], create_default_indexes=False) as ds:
                if not np.array_equal(ds['time'].values[t_start:t_end], times_expected):
                    raise ValueError(f"Timestamp mismatch in {s3_key}")
                if verify_coords:
                    cx = ((ds['x'].isel(node=slice(c_start, c_end)).values[local_idx] + 180.0) % 360.0) - 180.0
                    cy = ds['y'].isel(node=slice(c_start, c_end)).values[local_idx]
                    np.testing.assert_allclose(cx, sel_info['x'][reg_pos], atol=1e-6)
                    np.testing.assert_allclose(cy, sel_info['y'][reg_pos], atol=1e-6)

                for vn in var_names:
                    expected_u = 'm' if 'zeta' in vn else 'm s-1'
                    if ds[vn].attrs.get('units') != expected_u:
                        raise ValueError(f"Unexpected units in {s3_key}:{vn} -> {ds[vn].attrs.get('units')}")

                chunk_res = {vn: np.empty((n_t, len(reg_pos)), dtype=np.float32) for vn in var_names}
                node_dim = ds['x'].dims[0]
                for b0 in range(0, n_t, batch_hours):
                    b1 = min(b0 + batch_hours, n_t)
                    sl_t = slice(t_start + b0, t_start + b1)
                    sl_n = slice(c_start, c_end)
                    for vn in var_names:
                        arr = ds[vn].isel(time=sl_t, **{node_dim: sl_n}).values[:, local_idx].astype(np.float32)
                        lim = 50.0 if 'zeta' in vn else 25.0
                        arr = np.where(np.isfinite(arr) & (np.abs(arr) <= lim), arr, np.nan).astype(np.float32)
                        chunk_res[vn][b0:b1] = arr
                return reg_pos, chunk_res

    with ThreadPoolExecutor(max_workers=min(3, max(1, len(active_chunks)))) as pool:
        for reg_pos, chunk_res in pool.map(_read_chunk, active_chunks):
            for vn in var_names:
                out[vn][:, reg_pos] = chunk_res[vn]
    gc.collect()
    return out


def _fetch_gfs_subgrid(
    cycle_date: str,
    cycle_hh: str,
    patch: DomainPatch,
    through_hour: int = DEFAULT_THROUGH_HOUR,
) -> dict:
    """Fetches full 2D 0.25-deg GFS regional subgrids for f000..f{through_hour:03d}."""
    lat_all = 90.0 - 0.25 * np.arange(721, dtype=np.float64)
    lon_all = 0.25 * np.arange(1440, dtype=np.float64)
    lat_mask = (lat_all >= patch.lat_min - 0.75) & (lat_all <= patch.lat_max + 0.75)
    lon_mask = (lon_all >= patch.lon_min - 0.75) & (lon_all <= patch.lon_max + 0.75)

    # Sort latitude ascending for clean RegularGridInterpolator usage
    lat_indices = np.flatnonzero(lat_mask)[::-1].copy()
    lon_indices = np.flatnonzero(lon_mask).copy()
    gfs_lat = lat_all[lat_indices]
    gfs_lon = lon_all[lon_indices]

    session = _make_http_session()
    urls = [_gfs_url(cycle_date, cycle_hh, h) for h in range(through_hour + 1)]
    # Pre-check all .idx files first
    all_ranges = [_parse_gfs_idx_ranges(session, u, cycle_date, cycle_hh, timeout=25) for u in urls]

    n_t = through_hour + 1
    wind_u = np.empty((n_t, len(gfs_lat), len(gfs_lon)), dtype=np.float32)
    wind_v = np.empty_like(wind_u)
    msl = np.empty_like(wind_u)

    tls = threading.local()

    def _get_sess() -> requests.Session:
        if not hasattr(tls, 'sess'):
            tls.sess = _make_http_session()
        return tls.sess

    def _fetch_one_hour(lead_h: int):
        u = urls[lead_h]
        rng = all_ranges[lead_h]
        sess = _get_sess()
        hour_data = {}
        hour_checks = {}
        for var_name in ('msl', 'wind_u', 'wind_v'):
            lo, hi = rng[var_name]
            with sess.get(u, headers={'Range': f'bytes={lo}-{hi}'}, timeout=45) as resp:
                if resp.status_code != 206 or not resp.headers.get('Content-Range', '').startswith(f'bytes {lo}-{hi}/'):
                    raise ValueError(f"GFS range request failed for {u} [{lo}-{hi}]: status={resp.status_code}")
                buf = resp.content
            gid = ec.codes_new_from_message(buf)
            try:
                if (
                    ec.codes_get(gid, 'dataDate') != int(cycle_date)
                    or ec.codes_get(gid, 'dataTime') != int(cycle_hh) * 100
                    or ec.codes_get(gid, 'endStep') != lead_h
                ):
                    raise ValueError(f"GFS cycle/lead mismatch at {u} lead={lead_h}")
                units = ec.codes_get(gid, 'units')
                expected_u = 'Pa' if var_name == 'msl' else 'm s**-1'
                if units != expected_u:
                    raise ValueError(f"Unexpected GFS units for {var_name}: {units}")
                if (ec.codes_get(gid, 'Ni'), ec.codes_get(gid, 'Nj'), ec.codes_get(gid, 'scanningMode')) != (1440, 721, 0):
                    raise ValueError("Unexpected GFS grid geometry")
                vals = ec.codes_get_values(gid).reshape(721, 1440)
                sub = vals[np.ix_(lat_indices, lon_indices)].astype(np.float32)
                if not np.isfinite(sub).all():
                    raise ValueError(f"Non-finite GFS values in {var_name} f{lead_h:03d}")
                hour_data[var_name] = sub
                hour_checks[var_name] = {'bytes': [lo, hi], 'sha256': hashlib.sha256(buf).hexdigest()}
            finally:
                ec.codes_release(gid)
        return lead_h, hour_data, hour_checks

    audit_checks = [None] * n_t
    with ThreadPoolExecutor(max_workers=4) as pool:
        for lead_h, hdata, hchecks in pool.map(_fetch_one_hour, range(n_t)):
            msl[lead_h] = hdata['msl']
            wind_u[lead_h] = hdata['wind_u']
            wind_v[lead_h] = hdata['wind_v']
            audit_checks[lead_h] = {'url': urls[lead_h], 'fields': hchecks}

    return {
        'gfs_lat': gfs_lat,
        'gfs_lon': gfs_lon,
        'msl': msl,
        'wind_u': wind_u,
        'wind_v': wind_v,
        'audit': audit_checks,
    }


def fetch_raw_storms(
    probe_json: Path | None = None,
    raw_dir: Path = BOB_RAW_DIR,
    through_hour: int = DEFAULT_THROUGH_HOUR,
    event_filter: str | None = None,
) -> dict:
    """Downloads verified raw ADCIRC + 2D GFS subgrid NetCDFs per cyclone with resumability."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    probe_path = probe_json or (raw_dir / 'cycle_probe.json')
    probe = json.loads(probe_path.read_text()) if probe_path.exists() else probe_candidate_cycles(probe_path)

    events_map = _catalog_events_by_id()
    manifest_path = raw_dir / 'raw_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'storms': {}, 'errors': {}}
    fs = _make_s3fs()

    for eid, cyc_info in probe['selected_cycles'].items():
        if event_filter and event_filter not in eid:
            continue
        raw_nc = raw_dir / f"raw_{eid}.nc"
        if raw_nc.exists() and eid in manifest['storms']:
            logging.info(f"[fetch-raw] Skipping {eid} (already cached: {raw_nc.name})")
            continue

        ev = events_map[eid]
        c_date, c_hh = cyc_info['cycle_date'], cyc_info['cycle_hh']
        keys = _stofs_keys(c_date, c_hh)
        logging.info(f"[fetch-raw] Processing {eid} cycle {cyc_info['cycle_utc']}...")

        try:
            mesh_cache = _ensure_bob_mesh_cache(fs, keys['cwl'], raw_dir)
            sel = select_patch_and_chunks(ev, mesh_cache, max_chunks=5)
            patch: DomainPatch = sel['patch']
            logging.info(
                f"  [{eid}] patch={patch.patch_id} (center={patch.center_lat},{patch.center_lon}, "
                f"span={patch.span_deg} deg), reg_nodes={len(sel['global_idx'])}, active_chunks={sel['active_chunks']}"
            )

            # 1. Confirm GFS f000..f072 subgrid first
            gfs_res = _fetch_gfs_subgrid(c_date, c_hh, patch, through_hour=through_hour)
            logging.info(
                f"  [{eid}] GFS f000..f{through_hour:03d} verified: "
                f"msl_min={gfs_res['msl'].min()/100.0:.1f} hPa, max_wind={np.hypot(gfs_res['wind_u'], gfs_res['wind_v']).max():.2f} m/s"
            )

            cycle_dt = np.datetime64(f"{c_date[:4]}-{c_date[4:6]}-{c_date[6:8]}T{c_hh}:00:00")
            times = cycle_dt + np.arange(through_hour + 1).astype('timedelta64[h]')
            t_indices = np.arange(STOFS_FORECAST_OFFSET, STOFS_FORECAST_OFFSET + through_hour + 1)

            # 2. Check cwl - htp == swl identity at f000, f036, f{through_hour} on one chunk
            sample_t = np.array([STOFS_FORECAST_OFFSET, STOFS_FORECAST_OFFSET + 36, STOFS_FORECAST_OFFSET + through_hour], dtype=int)
            check_vals = {}
            c0 = sel['active_chunks'][0]
            c_start = c0 * sel['chunk_size']
            c_end = min((c0 + 1) * sel['chunk_size'], sel['n_nodes_global'])
            pos_mask = sel['chunk_id'] == c0
            local_idx = (sel['global_idx'][pos_mask] - c_start).astype(np.int64)
            for tag_k in ('cwl', 'htp', 'swl'):
                with fs.open('noaa-gestofs-pds/' + keys[tag_k], 'rb', block_size=262144, cache_type='readahead') as f:
                    with xr.open_dataset(f, engine='h5netcdf', drop_variables=['nvel', 'nope', 'nbou', 'element'], create_default_indexes=False) as ds:
                        node_dim = ds['x'].dims[0]
                        arr = ds['zeta'].isel(time=sample_t, **{node_dim: slice(c_start, c_end)}).values[:, local_idx].astype(np.float32)
                        check_vals[tag_k] = np.where(np.isfinite(arr) & (np.abs(arr) <= 50.0), arr, np.nan)
            both_wet = np.isfinite(check_vals['cwl']) & np.isfinite(check_vals['htp']) & np.isfinite(check_vals['swl'])
            diff_max = float(np.nanmax(np.abs((check_vals['cwl'][both_wet] - check_vals['htp'][both_wet]) - check_vals['swl'][both_wet])))
            htp_from_diff = diff_max < 1e-4
            logging.info(f"  [{eid}] Spot identity |cwl - htp - swl| max diff = {diff_max:.3e} m (use exact diff = {htp_from_diff})")

            # 3. Stream full 73h CWL, VEL, SWL (and HTP if diff >= 1e-4) in parallel
            if htp_from_diff:
                with ThreadPoolExecutor(max_workers=3) as fpool:
                    f_cwl = fpool.submit(_stream_adcirc_chunks, keys['cwl'], ('zeta',), t_indices, sel, times, 12, True)
                    f_vel = fpool.submit(_stream_adcirc_chunks, keys['vel'], ('u-vel', 'v-vel'), t_indices, sel, times, 12, True)
                    f_swl = fpool.submit(_stream_adcirc_chunks, keys['swl'], ('zeta',), t_indices, sel, times, 12, True)
                    cwl_data = f_cwl.result()
                    vel_data = f_vel.result()
                    swl_data = f_swl.result()
                zeta_htp = (cwl_data['zeta'] - swl_data['zeta']).astype(np.float32)
            else:
                with ThreadPoolExecutor(max_workers=4) as fpool:
                    f_cwl = fpool.submit(_stream_adcirc_chunks, keys['cwl'], ('zeta',), t_indices, sel, times, 12, True)
                    f_vel = fpool.submit(_stream_adcirc_chunks, keys['vel'], ('u-vel', 'v-vel'), t_indices, sel, times, 12, True)
                    f_swl = fpool.submit(_stream_adcirc_chunks, keys['swl'], ('zeta',), t_indices, sel, times, 12, True)
                    f_htp = fpool.submit(_stream_adcirc_chunks, keys['htp'], ('zeta',), t_indices, sel, times, 12, True)
                    cwl_data = f_cwl.result()
                    vel_data = f_vel.result()
                    swl_data = f_swl.result()
                    zeta_htp = f_htp.result()['zeta']

            attrs = ev.to_metadata()
            attrs.update(patch.to_attrs())
            attrs.update({
                's3_cwl_uri': f"s3://noaa-gestofs-pds/{keys['cwl']}",
                's3_vel_uri': f"s3://noaa-gestofs-pds/{keys['vel']}",
                's3_htp_uri': f"s3://noaa-gestofs-pds/{keys['htp']}",
                's3_swl_uri': f"s3://noaa-gestofs-pds/{keys['swl']}",
                'adcirc_cycle_utc': cyc_info['cycle_utc'],
                'weather_cycle_utc': cyc_info['cycle_utc'],
                'elevation_datum': 'Model_MSL_combined_water_level',
                'topo_datum': 'ADCIRC_native_depth_below_geoid_positive_up',
                'cwl_minus_htp_vs_swl_spot_max_diff_m': diff_max,
                'htp_derived_from_exact_cwl_minus_swl': int(htp_from_diff),
                'weather_source': 'GFS',
                'depth_attrs_json': json.dumps(sel['depth_attrs']),
            })

            raw_ds = xr.Dataset(
                {
                    'zeta': (('time', 'node'), cwl_data['zeta'], {'units': 'm'}),
                    'u-vel': (('time', 'node'), vel_data['u-vel'], {'units': 'm s-1'}),
                    'v-vel': (('time', 'node'), vel_data['v-vel'], {'units': 'm s-1'}),
                    'zeta_htp': (('time', 'node'), zeta_htp, {'units': 'm'}),
                    'zeta_swl': (('time', 'node'), swl_data['zeta'], {'units': 'm'}),
                    'depth': (('node',), sel['depth'].astype(np.float32), {'units': 'm'}),
                    'x': (('node',), sel['x'].astype(np.float64), {'units': 'degrees_east'}),
                    'y': (('node',), sel['y'].astype(np.float64), {'units': 'degrees_north'}),
                    'msl': (('time', 'gfs_lat', 'gfs_lon'), gfs_res['msl'], {'units': 'Pa'}),
                    'wind_u': (('time', 'gfs_lat', 'gfs_lon'), gfs_res['wind_u'], {'units': 'm s-1'}),
                    'wind_v': (('time', 'gfs_lat', 'gfs_lon'), gfs_res['wind_v'], {'units': 'm s-1'}),
                },
                coords={
                    'time': times,
                    'node': sel['global_idx'],
                    'gfs_lat': gfs_res['gfs_lat'],
                    'gfs_lon': gfs_res['gfs_lon'],
                },
                attrs=attrs,
            )
            raw_ds.to_netcdf(raw_nc, engine='h5netcdf', encoding={v: NC_COMP for v in raw_ds.data_vars})
            sha = hashlib.sha256(raw_nc.read_bytes()).hexdigest()
            manifest['storms'][eid] = {
                'raw_file': raw_nc.name,
                'sha256': sha,
                'cycle_utc': cyc_info['cycle_utc'],
                'span_deg': float(patch.span_deg),
                'reg_nodes': int(len(sel['global_idx'])),
                'active_chunks': sel['active_chunks'],
                'n_times': int(len(times)),
                'cwl_minus_htp_vs_swl_spot_max_diff_m': diff_max,
                'min_msl_hpa': round(float(gfs_res['msl'].min() / 100.0), 2),
                'max_wind_ms': round(float(np.hypot(gfs_res['wind_u'], gfs_res['wind_v']).max()), 2),
                'max_swl_m': round(float(np.nanmax(swl_data['zeta'])), 3),
                'gfs_audit_count': len(gfs_res['audit']),
            }
            manifest['errors'].pop(eid, None)
            manifest_path.write_text(json.dumps(manifest, indent=2))
            gc.collect()
            logging.info(f"  [{eid}] Saved raw cache -> {raw_nc.name} (max_swl={manifest['storms'][eid]['max_swl_m']} m)")
        except Exception as exc:
            manifest['errors'][eid] = f"{type(exc).__name__}: {exc}"
            manifest_path.write_text(json.dumps(manifest, indent=2))
            logging.error(f"  [{eid}] FAILED: {exc}")

    return manifest


def _delaunay_with_edge_limit(
    pts_xy: np.ndarray,
    max_edge_deg: float = MAX_TRI_EDGE_DEG,
    depth_node: np.ndarray | None = None,
    deep_max_edge_deg: float = 0.65,
) -> tuple[Delaunay, np.ndarray]:
    """Builds 2D Delaunay triangulation and marks valid simplices (guarding deep offshore vs coastal chords)."""
    tri = Delaunay(pts_xy)
    simplices = tri.simplices
    coords = pts_xy[simplices]  # (n_tri, 3, 2)
    e01 = np.hypot(coords[:, 0, 0] - coords[:, 1, 0], coords[:, 0, 1] - coords[:, 1, 1])
    e12 = np.hypot(coords[:, 1, 0] - coords[:, 2, 0], coords[:, 1, 1] - coords[:, 2, 1])
    e20 = np.hypot(coords[:, 2, 0] - coords[:, 0, 0], coords[:, 2, 1] - coords[:, 0, 1])
    max_e = np.maximum(np.maximum(e01, e12), e20)
    if depth_node is not None:
        is_deep = np.any(depth_node[simplices] > 100.0, axis=1)
        valid_simplex = np.where(is_deep, max_e <= deep_max_edge_deg, max_e <= max_edge_deg)
    else:
        valid_simplex = max_e <= max_edge_deg
    return tri, valid_simplex


def _barycentric_plan(tri: Delaunay, valid_simplex: np.ndarray, target_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precomputes simplex IDs and barycentric weights for vectorized multi-field linear interpolation."""
    simplex_ids = tri.find_simplex(target_xy)
    inside = (simplex_ids >= 0) & valid_simplex[np.maximum(simplex_ids, 0)]
    valid_ids = simplex_ids[inside]
    trans = tri.transform[valid_ids]  # (M, 3, 2)
    delta = target_xy[inside] - trans[:, 2, :]
    bary2 = np.einsum('mij,mj->mi', trans[:, :2, :], delta)
    bary = np.column_stack([bary2, 1.0 - bary2.sum(axis=1)]).astype(np.float64)
    return inside, valid_ids, bary


def _eval_barycentric(
    tri: Delaunay,
    inside: np.ndarray,
    valid_ids: np.ndarray,
    bary: np.ndarray,
    node_values: np.ndarray,
    n_targets: int,
) -> np.ndarray:
    """Evaluates barycentric interpolation on (N_nodes, N_fields) -> (n_targets, N_fields) with NaN outside."""
    n_fields = node_values.shape[1]
    out = np.full((n_targets, n_fields), np.nan, dtype=np.float32)
    if not np.any(inside):
        return out
    tri_verts = tri.simplices[valid_ids]  # (M, 3)
    gathered = node_values[tri_verts]  # (M, 3, F)
    out[inside] = np.einsum('mk,mkf->mf', bary, gathered).astype(np.float32)
    return out


def _summarize_structured_cube(nc_path: Path, nearest_max_override: int | None = None) -> dict:
    """Builds complete variable-level metadata & coverage summary for one structured cyclone cube."""
    group_info = resolve_canonical_storm_group(nc_path)
    with xr.open_dataset(nc_path, engine='h5netcdf') as ds:
        topo = ds['topo'].values
        ocean_mask = topo < 0.0
        times = ds['time'].values
        n_t = int(ds.sizes['time'])
        dt_hr = float((times[1] - times[0]) / np.timedelta64(1, 'h')) if n_t >= 2 else None
        swl = ds['surge_residual_h'].values
        htp = ds['tide_htp'].values
        cwl = ds['surge_h'].values
        msl = ds['msl'].values
        wu = ds['wind_u'].values
        wv = ds['wind_v'].values

        cwl_uri = str(ds.attrs.get('s3_cwl_uri', 'NOAA STOFS-2D-Global'))
        vel_uri = str(ds.attrs.get('s3_vel_uri', 'NOAA STOFS-2D-Global'))
        htp_uri = str(ds.attrs.get('s3_htp_uri', 'NOAA STOFS-2D-Global'))
        swl_uri = str(ds.attrs.get('s3_swl_uri', 'NOAA STOFS-2D-Global'))
        gfs_cycle = str(ds.attrs.get('weather_cycle_utc', 'unknown'))

        source_map = {
            'topo': f"ADCIRC native depth below geoid ({cwl_uri})",
            'surge_h': f"NOAA STOFS-2D-Global fields.cwl.nc ({cwl_uri})",
            'surge_u': f"NOAA STOFS-2D-Global fields.cwl.vel.nc ({vel_uri})",
            'surge_v': f"NOAA STOFS-2D-Global fields.cwl.vel.nc ({vel_uri})",
            'tide_htp': f"NOAA STOFS-2D-Global fields.htp.nc ({htp_uri})",
            'surge_residual_h': f"NOAA STOFS-2D-Global fields.swl.nc ({swl_uri})",
            'wind_u': f"NOAA GFS 0.25 deg bilinear ({gfs_cycle})",
            'wind_v': f"NOAA GFS 0.25 deg bilinear ({gfs_cycle})",
            'msl': f"NOAA GFS 0.25 deg bilinear ({gfs_cycle})",
        }
        datum_map = {
            'topo': str(ds.attrs.get('topo_datum', 'ADCIRC_native_depth_below_geoid_positive_up')),
            'surge_h': str(ds.attrs.get('elevation_datum', 'Model_MSL_combined_water_level')),
            'surge_u': 'depth_averaged_barotropic_velocity',
            'surge_v': 'depth_averaged_barotropic_velocity',
            'tide_htp': 'Model_MSL_harmonic_tide',
            'surge_residual_h': 'Model_MSL_non_tidal_surge_residual',
            'wind_u': '10m_above_surface',
            'wind_v': '10m_above_surface',
            'msl': 'mean_sea_level_pressure',
        }
        variables_meta = {}
        for vname, src in source_map.items():
            arr = ds[vname].values
            variables_meta[vname] = {
                'source': src,
                'physical_units': str(ds[vname].attrs.get('units', 'unknown')),
                'datum': datum_map[vname],
                'is_fallback_or_synthetic': False,
                'min_val': round(float(np.nanmin(arr)), 4),
                'max_val': round(float(np.nanmax(arr)), 4),
            }

        cwl_diff_cm = float(np.max(np.abs((cwl - htp) - swl)[:, ocean_mask]) * 100.0)
        return {
            'file': nc_path.name,
            'canonical_storm_id': group_info['canonical_storm_id'],
            'event_id': str(ds.attrs.get('event_id')),
            'storm_name': str(ds.attrs.get('storm_name')),
            'cycle_utc': str(ds.attrs.get('adcirc_cycle_utc')),
            'patch_id': str(ds.attrs.get('patch_id')),
            'span_deg': float(ds.attrs.get('span_deg')),
            'temporal_coverage': {
                'timesteps': n_t,
                't_start_utc': pd.Timestamp(times[0]).strftime('%Y-%m-%dT%H:%M:%SZ'),
                't_end_utc': pd.Timestamp(times[-1]).strftime('%Y-%m-%dT%H:%M:%SZ'),
                'dt_hr': dt_hr,
            },
            'n_times': n_t,
            'ocean_cells': int(ocean_mask.sum()),
            'land_cells': int((~ocean_mask).sum()),
            'shelf_lt40m_cells': int(((topo < 0.0) & (topo > -40.0)).sum()),
            'shelf_lt10m_cells': int(((topo < 0.0) & (topo > -10.0)).sum()),
            'min_msl_hpa': round(float(msl.min() / 100.0), 2),
            'max_wind_ms': round(float(np.hypot(wu, wv).max()), 2),
            'peak_cwl_m': round(float(cwl[:, ocean_mask].max()), 3),
            'peak_swl_full_m': round(float(swl[:, ocean_mask].max()), 3),
            'peak_swl_target_t36_72_m': round(float(swl[36:, ocean_mask].max()), 3) if n_t > 36 else None,
            'cwl_minus_htp_vs_swl_grid_max_diff_cm': round(cwl_diff_cm, 4),
            'nearest_ocean_cells_max': int(nearest_max_override if nearest_max_override is not None else ds.attrs.get('nearest_ocean_cells_max', 0)),
            'variables': variables_meta,
        }


def build_causal_coastal_grid_from_raw(raw_nc: Path, out_nc: Path, max_edge_deg: float = MAX_TRI_EDGE_DEG) -> dict:
    """
    Converts a raw Bay of Bengal cyclone NetCDF (ADCIRC unstructured + 2D GFS) into a strict 256x256
    structured_surge_*.nc cube using ONLY causal per-hour wet nodes and coastal Delaunay masking.
    """
    raw_nc = Path(raw_nc)
    out_nc = Path(out_nc)
    with xr.open_dataset(raw_nc, engine='h5netcdf') as rds:
        patch = DomainPatch.from_dataset(rds)
        lat_1d, lon_1d = patch.grid_1d()
        gx, gy = patch.meshgrid()
        target_xy = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
        n_px = target_xy.shape[0]
        h_res, w_res = patch.resolution, patch.resolution

        pts_xy = np.column_stack([rds['x'].values.astype(np.float64), rds['y'].values.astype(np.float64)])
        depth_node = rds['depth'].values.astype(np.float32)
        topo_node = -depth_node

        tri_all, valid_simp_all = _delaunay_with_edge_limit(pts_xy, max_edge_deg=max_edge_deg, depth_node=depth_node)
        inside_all, sids_all, bary_all = _barycentric_plan(tri_all, valid_simp_all, target_xy)
        topo_flat = _eval_barycentric(tri_all, inside_all, sids_all, bary_all, topo_node[:, None], n_px)[:, 0]
        # Pixels outside valid mesh simplices are terrestrial land beyond ADCIRC floodplain coverage
        topo_grid = np.where(np.isfinite(topo_flat), topo_flat, 5.0).reshape(h_res, w_res).astype(np.float32)
        srtm_tif = RAW_DIR / 'srtm_puri.tif'
        if patch.patch_id == 'odisha_ind' and srtm_tif.exists():
            import rioxarray
            with rioxarray.open_rasterio(srtm_tif, masked=True) as lda:
                land = lda.squeeze().interp(x=lon_1d, y=lat_1d, method='linear').values.astype(np.float32)
                fill_land = (topo_grid >= 0.0) & np.isfinite(land) & (land > 0.0)
                topo_grid[fill_land] = land[fill_land]

        ocean_mask = topo_grid < 0.0
        ocean_flat = ocean_mask.ravel()
        ocean_xy = target_xy[ocean_flat]
        n_ocean = int(ocean_mask.sum())
        if n_ocean < 50:
            raise ValueError(f"{raw_nc.name}: insufficient ocean cells ({n_ocean})")

        times = rds['time'].values
        n_t = len(times)
        zeta = rds['zeta'].values.astype(np.float32)
        u_vel = rds['u-vel'].values.astype(np.float32)
        v_vel = rds['v-vel'].values.astype(np.float32)
        zeta_htp = rds['zeta_htp'].values.astype(np.float32)
        zeta_swl = rds['zeta_swl'].values.astype(np.float32)

        # GFS bilinear regridding onto patch grid
        gfs_lat = rds['gfs_lat'].values.astype(np.float64)
        gfs_lon = rds['gfs_lon'].values.astype(np.float64)
        t_axis = np.arange(n_t, dtype=np.float64)
        t_grid, y_grid, x_grid = np.meshgrid(t_axis, lat_1d.astype(np.float64), lon_1d.astype(np.float64), indexing='ij')
        eval_pts = np.column_stack([t_grid.ravel(), y_grid.ravel(), x_grid.ravel()])

        meteo_out = {}
        for var_name in ('wind_u', 'wind_v', 'msl'):
            arr = rds[var_name].values.astype(np.float32)
            rgi = RegularGridInterpolator((t_axis, gfs_lat, gfs_lon), arr, method='linear', bounds_error=True)
            grid_vals = rgi(eval_pts).reshape(n_t, h_res, w_res).astype(np.float32)
            if not np.isfinite(grid_vals).all():
                raise ValueError(f"{raw_nc.name}: non-finite interpolated {var_name}")
            meteo_out[var_name] = grid_vals

        surge_h = np.zeros((n_t, h_res, w_res), dtype=np.float32)
        surge_u = np.zeros_like(surge_h)
        surge_v = np.zeros_like(surge_h)
        tide_htp = np.zeros_like(surge_h)
        surge_res_h = np.zeros_like(surge_h)

        # Cache triangulation weights per wet-node mask; each hour t uses ONLY wet_t at time t.
        tri_cache: dict[bytes, tuple] = {}
        nearest_fallback_counts = []
        wet_node_counts = []

        for t_idx in range(n_t):
            wet_t = (
                np.isfinite(zeta[t_idx]) & (np.abs(zeta[t_idx]) <= 50.0)
                & np.isfinite(u_vel[t_idx]) & (np.abs(u_vel[t_idx]) <= 25.0)
                & np.isfinite(v_vel[t_idx]) & (np.abs(v_vel[t_idx]) <= 25.0)
                & np.isfinite(zeta_htp[t_idx]) & (np.abs(zeta_htp[t_idx]) <= 50.0)
                & np.isfinite(zeta_swl[t_idx]) & (np.abs(zeta_swl[t_idx]) <= 50.0)
            )
            n_wet = int(wet_t.sum())
            if n_wet < 80:
                raise ValueError(f"{raw_nc.name} t={t_idx}: too few wet nodes ({n_wet})")
            wet_node_counts.append(n_wet)

            mask_key = np.packbits(wet_t).tobytes()
            pts_wet = pts_xy[wet_t]
            if mask_key not in tri_cache:
                tri_t, vs_t = _delaunay_with_edge_limit(pts_wet, max_edge_deg=max_edge_deg, depth_node=depth_node[wet_t])
                ins_t, sids_t, bary_t = _barycentric_plan(tri_t, vs_t, ocean_xy)
                tri_cache[mask_key] = (tri_t, ins_t, sids_t, bary_t)
            tri_t, ins_t, sids_t, bary_t = tri_cache[mask_key]

            node_fields_t = np.column_stack([
                zeta[t_idx, wet_t],
                u_vel[t_idx, wet_t],
                v_vel[t_idx, wet_t],
                zeta_htp[t_idx, wet_t],
                zeta_swl[t_idx, wet_t],
            ]).astype(np.float32)

            oc_vals = _eval_barycentric(tri_t, ins_t, sids_t, bary_t, node_fields_t, n_ocean)
            gap = np.isnan(oc_vals[:, 0])
            nearest_fallback_counts.append(int(gap.sum()))
            if np.any(gap):
                nn = NearestNDInterpolator(pts_wet, node_fields_t)
                oc_vals[gap] = nn(ocean_xy[gap]).astype(np.float32)

            h_t = np.zeros(n_px, dtype=np.float32)
            u_t = np.zeros(n_px, dtype=np.float32)
            v_t = np.zeros(n_px, dtype=np.float32)
            htp_t = np.zeros(n_px, dtype=np.float32)
            swl_t = np.zeros(n_px, dtype=np.float32)

            h_t[ocean_flat] = oc_vals[:, 0]
            u_t[ocean_flat] = oc_vals[:, 1]
            v_t[ocean_flat] = oc_vals[:, 2]
            htp_t[ocean_flat] = oc_vals[:, 3]
            swl_t[ocean_flat] = oc_vals[:, 4]

            h_2d = h_t.reshape(h_res, w_res)
            u_2d = u_t.reshape(h_res, w_res)
            v_2d = v_t.reshape(h_res, w_res)
            htp_2d = htp_t.reshape(h_res, w_res)
            swl_2d = swl_t.reshape(h_res, w_res)

            h_2d = np.where(ocean_mask, np.maximum(h_2d, topo_grid), 0.0).astype(np.float32)
            wet_col = ocean_mask & ((h_2d - topo_grid) > 0.05)
            surge_h[t_idx] = h_2d
            surge_u[t_idx] = np.where(wet_col, u_2d, 0.0).astype(np.float32)
            surge_v[t_idx] = np.where(wet_col, v_2d, 0.0).astype(np.float32)
            tide_htp[t_idx] = np.where(ocean_mask, htp_2d, 0.0).astype(np.float32)
            surge_res_h[t_idx] = np.where(ocean_mask, swl_2d, 0.0).astype(np.float32)

        # Ensure u/v are non-trivial on wet cells
        if np.allclose(surge_u, 0.0) and np.allclose(surge_v, 0.0):
            raise ValueError(f"{raw_nc.name}: interpolated ADCIRC velocity is identically zero")

        attrs = {k: (v.item() if hasattr(v, 'item') else v) for k, v in rds.attrs.items()}
        attrs.update(patch.to_attrs())
        attrs.update({
            'event_type': 'cyclone',
            'is_baseline': 0,
            'velocity_is_synthetic_fallback': 0,
            'has_true_adcirc_vel': 1,
            'msl_is_fallback_constant': 0,
            'wind_is_zero_fallback': 0,
            'forcing_units_declared': 1,
            'topo_is_synthetic': 0,
            'weather_source': 'GFS',
            'elevation_datum': 'Model_MSL_combined_water_level',
            'topo_datum': 'ADCIRC_native_depth_below_geoid_positive_up',
            'has_htp_tide': 1,
            'has_swl_surge': 1,
            'velocity_method': 'adcirc_causal_wet_node_linear',
            'meteo_was_regridded': 1,
            'meteo_source_file': raw_nc.name,
            'max_tri_edge_deg': float(max_edge_deg),
            'wet_node_min': int(min(wet_node_counts)),
            'wet_node_max': int(max(wet_node_counts)),
            'nearest_ocean_cells_max': int(max(nearest_fallback_counts)),
            'tri_cache_size': int(len(tri_cache)),
        })

        out_ds = xr.Dataset(
            {
                'topo': (('y', 'x'), topo_grid, {'units': 'm'}),
                'surge_h': (('time', 'y', 'x'), surge_h, {'units': 'm'}),
                'surge_u': (('time', 'y', 'x'), surge_u, {'units': 'm s-1'}),
                'surge_v': (('time', 'y', 'x'), surge_v, {'units': 'm s-1'}),
                'tide_htp': (('time', 'y', 'x'), tide_htp, {'units': 'm'}),
                'surge_residual_h': (('time', 'y', 'x'), surge_res_h, {'units': 'm'}),
                'wind_u': (('time', 'y', 'x'), meteo_out['wind_u'], {'units': 'm s-1'}),
                'wind_v': (('time', 'y', 'x'), meteo_out['wind_v'], {'units': 'm s-1'}),
                'msl': (('time', 'y', 'x'), meteo_out['msl'], {'units': 'Pa'}),
            },
            coords={'time': times, 'y': lat_1d, 'x': lon_1d},
            attrs=attrs,
        )
        out_ds.x.attrs['units'] = 'degrees_east'
        out_ds.y.attrs['units'] = 'degrees_north'
        out_nc.parent.mkdir(parents=True, exist_ok=True)
        out_ds.to_netcdf(out_nc, engine='h5netcdf', encoding={v: NC_COMP for v in out_ds.data_vars})

    return _summarize_structured_cube(out_nc, nearest_max_override=int(max(nearest_fallback_counts)))


def build_all_grids(raw_dir: Path = BOB_RAW_DIR, out_dir: Path = BOB_TENSORS_DIR, overwrite: bool = False) -> dict:
    """Offline builder converting cached raw_*.nc cyclone cubes into strict 256x256 structured tensors + manifest."""
    raw_files = sorted(Path(raw_dir).glob('raw_*.nc'))
    if not raw_files:
        raise FileNotFoundError(f"No raw_*.nc files found in {raw_dir}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    built_paths = []
    for raw_nc in raw_files:
        eid = raw_nc.stem.removeprefix('raw_')
        out_nc = out_dir / f"structured_surge_{eid}.nc"
        if out_nc.exists() and not overwrite:
            logging.info(f"[build-grids] Reusing existing {out_nc.name}")
            built_paths.append(out_nc)
            summaries.append(_summarize_structured_cube(out_nc))
        else:
            logging.info(f"[build-grids] Interpolating {raw_nc.name} -> {out_nc.name}...")
            s = build_causal_coastal_grid_from_raw(raw_nc, out_nc)
            summaries.append(s)
            built_paths.append(out_nc)
            logging.info(
                f"  built {out_nc.name}: ocean={s['ocean_cells']}, shelf<40m={s['shelf_lt40m_cells']}, "
                f"min_msl={s['min_msl_hpa']} hPa, max_wind={s['max_wind_ms']} m/s, "
                f"peak_swl(t36..72)={s['peak_swl_target_t36_72_m']} m"
            )

    strict_errors = validate_strict_cyclone_training_files(sorted(built_paths))
    train_files, val_files, test_files, split_meta = split_by_canonical_storm_id(sorted(built_paths))

    manifest = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'tensor_dir': str(out_dir),
        'num_simulations': len(built_paths),
        'strict_validation_errors': strict_errors,
        'split_meta': split_meta,
        'train_files': [p.name for p in train_files],
        'val_files': [p.name for p in val_files],
        'test_files': [p.name for p in test_files],
        'tensor_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(built_paths)},
        'simulations': summaries,
    }
    (out_dir / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2))
    if strict_errors:
        raise RuntimeError(f"Strict cyclone validation failed: {strict_errors}")
    logging.info(
        f"[build-grids] Validated {len(built_paths)} strict cyclone cubes | "
        f"train={len(train_files)} {split_meta['train_ids']} | val={len(val_files)} {split_meta['val_ids']} | "
        f"test={len(test_files)} {split_meta['test_ids']}"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_probe = sub.add_parser('probe', help='Probe pre-landfall STOFS-2D-Global and GFS cycles.')
    p_probe.add_argument('--output', type=Path, default=BOB_RAW_DIR / 'cycle_probe.json')
    p_probe.add_argument('--timeout', type=int, default=8)

    p_fetch = sub.add_parser('fetch-raw', help='Download regional ADCIRC + 2D GFS subgrid NetCDFs.')
    p_fetch.add_argument('--probe-json', type=Path, default=BOB_RAW_DIR / 'cycle_probe.json')
    p_fetch.add_argument('--raw-dir', type=Path, default=BOB_RAW_DIR)
    p_fetch.add_argument('--through-hour', type=int, default=DEFAULT_THROUGH_HOUR)
    p_fetch.add_argument('--event', type=str, default=None)

    p_build = sub.add_parser('build-grids', help='Build offline causal 256x256 structured cyclone tensors.')
    p_build.add_argument('--raw-dir', type=Path, default=BOB_RAW_DIR)
    p_build.add_argument('--out-dir', type=Path, default=BOB_TENSORS_DIR)
    p_build.add_argument('--overwrite', action='store_true')

    args = parser.parse_args()
    if args.cmd == 'probe':
        rep = probe_candidate_cycles(output_json=args.output, timeout=args.timeout)
        print(f"Verified pre-landfall cycles: {rep['n_verified_cyclones']}/{rep['n_target_cyclones']}")
    elif args.cmd == 'fetch-raw':
        rep = fetch_raw_storms(args.probe_json, raw_dir=args.raw_dir, through_hour=args.through_hour, event_filter=args.event)
        print(f"Fetched storms: {len(rep['storms'])} | Errors: {len(rep['errors'])}")
        if len(rep['storms']) < 5:
            raise SystemExit(1)
    elif args.cmd == 'build-grids':
        rep = build_all_grids(raw_dir=args.raw_dir, out_dir=args.out_dir, overwrite=args.overwrite)
        print(f"Built & validated {rep['num_simulations']} cyclone tensors -> {args.out_dir}")


if __name__ == '__main__':
    main()
