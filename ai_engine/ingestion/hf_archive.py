# hf_archive.py


from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

import json, logging, sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import CHECKPOINTS_DIR, DATA_DIR, HF_DATASET_REPO, MANIFEST_PATH, PROCESSED_DIR, RAW_DIR, STD_ATM_PA, TRAINING_TENSORS_DIR, UNSTRUCTURED_DIR, DomainPatch
from ingestion.global_catalog import resolve_canonical_storm_group


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


ARCHIVE_PATTERNS = [
    'manifest.json',
    'raw/*.tif',
    'raw/topo_*.nc',
    'raw/etopo2022_*.nc',
    'raw_unstructured/unstructured_surge_*.nc',
    'processed/meteo_*.nc',
    'processed/wind_*.nc',
    'training_tensors/structured_surge_*.nc'
]


def _repo_configured(repo_id: str) -> bool:
    """Validates Hugging Face dataset repository ID (e.g. 'SrimanNar/global-cyclone-surge')."""

    if not repo_id or '/' not in repo_id:

        return False

    placeholder_tokens = ('YOUR_USERNAME', '<username>', 'placeholder')

    return not any(tok.lower() in repo_id.lower() for tok in placeholder_tokens)


def build_manifest(output_path: Path | None = MANIFEST_PATH) -> dict:
    """
        Scans local data dirs & writes a variable-level JSON dataset manifest documenting every
        simulation's event type (cyclone vs calm_tide_baseline), source, units, datum,
        fallback/synthetic flags, coordinate alignment, and temporal coverage.
    """

    unstructured_map = {p.stem.replace('unstructured_surge_', ''): p for p in sorted(UNSTRUCTURED_DIR.glob('unstructured_surge_*.nc'))}
    structured_map = {p.stem.replace('structured_surge_', ''): p for p in sorted(TRAINING_TENSORS_DIR.glob('structured_surge_*.nc'))}
    all_tags = sorted(set(unstructured_map.keys()) | set(structured_map.keys()))

    simulations = {}
    basin_summary: dict[str, int] = {}
    hemisphere_summary = {'NH': 0, 'SH': 0}
    cyclone_count = 0
    calm_tide_count = 0

    for event_tag in all_tags:
        nc_path = structured_map.get(event_tag) or unstructured_map.get(event_tag)
        raw_path = unstructured_map.get(event_tag)
        zeta_var = 'surge_h' if event_tag in structured_map else 'zeta'
        group_info = resolve_canonical_storm_group(nc_path)
        is_baseline = bool(group_info.get('is_baseline', False))
        event_type = 'calm_tide_baseline' if is_baseline else 'cyclone'
        if group_info['resolution_status'] == 'unresolved':
            event_type = 'unknown'
        elif is_baseline:
            calm_tide_count += 1
        else:
            cyclone_count += 1

        raw_vel_zero = False
        raw_node_count = None
        if raw_path and raw_path.exists():
            with xr.open_dataset(raw_path, engine = 'h5netcdf') as rds:
                raw_node_count = int(rds.sizes.get('node', 0))
                if 'u-vel' in rds.data_vars and 'v-vel' in rds.data_vars:
                    raw_u_max = float(np.nanmax(np.abs(rds['u-vel'].values)))
                    raw_v_max = float(np.nanmax(np.abs(rds['v-vel'].values)))
                    raw_vel_zero = (raw_u_max == 0.0 and raw_v_max == 0.0)
                else:
                    raw_vel_zero = True

        meteo_file = None
        for cand_m in (PROCESSED_DIR/f'meteo_{event_tag}.nc', PROCESSED_DIR/f'wind_{event_tag}.nc'):
            if cand_m.exists():
                meteo_file = cand_m
                break

        with xr.open_dataset(nc_path, engine = 'h5netcdf') as ds:
            patch = DomainPatch.from_dataset(ds)
            basin = str(ds.attrs.get('basin', group_info.get('basin', 'NI'))).upper()
            t_vals = ds['time'].values
            t_deltas_hr = np.diff(t_vals).astype('timedelta64[m]').astype(float)/60.0 if len(t_vals) >= 2 else np.array([])
            peak_m = float(np.nanmax(ds[zeta_var].values))
            min_m = float(np.nanmin(ds[zeta_var].values))

            max_wind_ms = None
            if 'wind_u' in ds.data_vars and 'wind_v' in ds.data_vars:
                w_mag = np.sqrt(ds['wind_u'].values**2 + ds['wind_v'].values**2)
                max_wind_ms = round(float(np.nanmax(w_mag)), 2)

            min_msl_hpa = max_msl_hpa = None
            msl_is_constant_fallback = False
            if 'msl' in ds.data_vars:
                msl_vals = ds['msl'].values
                min_msl_hpa = round(float(np.nanmin(msl_vals))/100.0, 2)
                max_msl_hpa = round(float(np.nanmax(msl_vals))/100.0, 2)
                msl_is_constant_fallback = bool(ds.attrs.get('msl_is_fallback_constant', 0) or np.allclose(msl_vals, STD_ATM_PA, atol=1e-2, rtol=0))

            coord_align = {'checked': False}
            if meteo_file is not None and 'x' in ds.coords and 'y' in ds.coords:
                with xr.open_dataset(meteo_file, engine = 'h5netcdf') as mds:
                    if 'x' in mds.coords and 'y' in mds.coords and len(mds['x']) == len(ds['x']) and len(mds['y']) == len(ds['y']):
                        dx_err = float(np.max(np.abs(ds['x'].values - mds['x'].values)))
                        dy_err = float(np.max(np.abs(ds['y'].values - mds['y'].values)))
                        coord_align = {
                            'checked': True,
                            'meteo_source_file': meteo_file.name,
                            'max_dx_deg': round(dx_err, 5),
                            'max_dy_deg': round(dy_err, 5),
                            'aligned_within_1e4_deg': bool(dx_err <= 1e-4 and dy_err <= 1e-4),
                        }

            variables_meta = {}
            raw_vel_zero = raw_vel_zero or bool(ds.attrs.get('velocity_is_synthetic_fallback', False))
            source_velocity = bool(ds.attrs.get('has_true_adcirc_vel', False)) and not raw_vel_zero
            meteo_source = ds.attrs.get('weather_source', 'unknown')
            fallback_wind = bool(ds.attrs.get('wind_is_zero_fallback', False))
            if 'topo' in ds.data_vars:
                t_arr = ds['topo'].values
                variables_meta['topo'] = {
                    'source': 'local_geotiffs (bathymetry_bay_of_bengal.tif + srtm_puri.tif)' if patch.patch_id == 'odisha_ind' else 'ETOPO/Copernicus_DEM',
                    'physical_units': 'm',
                    'datum': ds.attrs.get('topo_datum', 'unknown'),
                    'is_fallback_or_synthetic': bool(ds.attrs['topo_is_synthetic']) if 'topo_is_synthetic' in ds.attrs else None,
                    'fallback_reason': None,
                    'min_val': round(float(np.nanmin(t_arr)), 4),
                    'max_val': round(float(np.nanmax(t_arr)), 4),
                }
            if zeta_var in ds.data_vars:
                variables_meta[zeta_var] = {
                    'source': f"NOAA STOFS-2D-Global / GESTOFS operational ADCIRC fields.cwl.nc ({raw_node_count} unstructured nodes)" if raw_node_count else 'NOAA STOFS-2D-Global / GESTOFS',
                    'physical_units': 'm',
                    'datum': ds.attrs.get('elevation_datum', 'unknown'),
                    'is_fallback_or_synthetic': False,
                    'fallback_reason': None,
                    'min_val': round(min_m, 4),
                    'max_val': round(peak_m, 4),
                }
            for vel_var in ('surge_u', 'surge_v'):
                if vel_var in ds.data_vars:
                    v_arr = ds[vel_var].values
                    variables_meta[vel_var] = {
                        'source': '2D_Poisson_continuity + Coriolis_Ekman_synthetic_solver (mesh_interpolator.py)' if raw_vel_zero else ('ADCIRC' if source_velocity else 'unknown'),
                        'physical_units': 'm s**-1',
                        'datum': 'depth_averaged_barotropic_velocity',
                        'is_fallback_or_synthetic': bool(raw_vel_zero) if raw_vel_zero or source_velocity else None,
                        'fallback_reason': 'Source velocities missing, zero or flagged synthetic' if raw_vel_zero else None,
                        'min_val': round(float(np.nanmin(v_arr)), 4),
                        'max_val': round(float(np.nanmax(v_arr)), 4),
                    }
            for w_var in ('wind_u', 'wind_v'):
                if w_var in ds.data_vars:
                    w_arr = ds[w_var].values
                    variables_meta[w_var] = {
                        'source': 'zero_wind_fallback' if fallback_wind else meteo_source,
                        'physical_units': 'm s**-1',
                        'datum': '10m_above_surface',
                        'is_fallback_or_synthetic': fallback_wind if fallback_wind or meteo_source != 'unknown' else None,
                        'fallback_reason': None if not fallback_wind else 'Missing meteo forcing file',
                        'min_val': round(float(np.nanmin(w_arr)), 4),
                        'max_val': round(float(np.nanmax(w_arr)), 4),
                    }
            if 'msl' in ds.data_vars:
                variables_meta['msl'] = {
                    'source': 'constant_STD_ATM_PA_fallback' if msl_is_constant_fallback else meteo_source,
                    'physical_units': 'Pa',
                    'datum': 'mean_sea_level_pressure',
                    'is_fallback_or_synthetic': bool(msl_is_constant_fallback),
                    'fallback_reason': f"Constant {STD_ATM_PA} Pa or declared fallback" if msl_is_constant_fallback else None,
                    'min_val': round(float(np.nanmin(ds['msl'].values)), 2),
                    'max_val': round(float(np.nanmax(ds['msl'].values)), 2),
                }

        basin_summary[basin] = basin_summary.get(basin, 0) + 1
        hemisphere_summary[patch.hemisphere] = hemisphere_summary.get(patch.hemisphere, 0) + 1

        simulations[event_tag] = {
            'canonical_storm_id': group_info['canonical_storm_id'],
            'catalog_event_id': group_info['catalog_event_id'],
            'event_type': event_type,
            'is_cyclone_event': event_type == 'cyclone',
            'basin': basin,
            'hemisphere': patch.hemisphere,
            'patch_id': patch.patch_id,
            'center_lat': patch.center_lat,
            'center_lon': patch.center_lon,
            'temporal_coverage': {
                'timesteps': int(len(t_vals)),
                't_start_utc': str(t_vals[0]),
                't_end_utc': str(t_vals[-1]),
                'dt_min_hr': float(np.min(t_deltas_hr)) if len(t_deltas_hr) else None,
                'dt_max_hr': float(np.max(t_deltas_hr)) if len(t_deltas_hr) else None,
            },
            'peak_water_level_m': round(peak_m, 4),
            'max_wind_ms': max_wind_ms,
            'min_pressure_hpa': min_msl_hpa,
            'max_pressure_hpa': max_msl_hpa,
            'has_raw_unstructured': event_tag in unstructured_map,
            'has_meteo_forcing': meteo_file is not None,
            'has_structured_tensor': event_tag in structured_map,
            'coordinate_alignment': coord_align,
            'variables': variables_meta,
        }

    static_files = sorted({p.name for p in list(RAW_DIR.glob('*.tif')) + list(RAW_DIR.glob('*.nc'))})

    manifest = {
        'updated_utc': datetime.now(timezone.utc).isoformat(),
        'num_simulations': len(simulations),
        'num_cyclone_events': cyclone_count,
        'num_calm_tide_baselines': calm_tide_count,
        'basins': basin_summary,
        'hemispheres': hemisphere_summary,
        'static_layers': static_files,
        'simulations': simulations,
    }

    if output_path is not None:
        Path(output_path).write_text(json.dumps(manifest, indent = 2))

    logging.info(
        f"Updated manifest ({len(simulations)} simulation(s): {cyclone_count} cyclone(s), "
        f"{calm_tide_count} calm-tide baseline(s) across basins {basin_summary})."
    )

    return manifest


def pull_archive(repo_id: str = HF_DATASET_REPO) -> bool:
    """Downloads any archived global storm tensors from private HF dataset repo into ai_engine/data/ (skips existing local files)."""

    if not _repo_configured(repo_id):
        logging.info("HF_DATASET_REPO not configured; skipping cloud pull.")

        return False

    try:
        from huggingface_hub import snapshot_download

        logging.info(f"Syncing archived global tensors from HF dataset '{repo_id}'...")

        snapshot_download(repo_id = repo_id, repo_type = 'dataset', local_dir = str(DATA_DIR), allow_patterns = ARCHIVE_PATTERNS)

        logging.info("HF dataset pull complete.")

        return True
    except Exception as e:
        logging.warning(f"HF pull skipped ({e}). Proceeding with local/NOAA sources.")

        return False


def push_archive(repo_id: str = HF_DATASET_REPO, include_best_chkpt: bool = False):
    """Builds manifest.json & uploads all local global storm tensors to private HF dataset repo."""

    if not _repo_configured(repo_id):
        raise ValueError("Set a valid HF_DATASET_REPO = '<username>/<dataset>' in config.py or env first.")

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id = repo_id, repo_type = 'dataset', private = True, exist_ok = True)

    manifest = build_manifest()

    logging.info(
        f"Uploading {manifest['num_simulations']} simulation(s) "
        f"({manifest['num_cyclone_events']} cyclone(s), {manifest['num_calm_tide_baselines']} calm-tide baseline(s)) "
        f"to private HF dataset '{repo_id}'..."
    )

    api.upload_folder(
        folder_path = str(DATA_DIR),
        repo_id = repo_id,
        repo_type = 'dataset',
        allow_patterns = ARCHIVE_PATTERNS,
        commit_message = f"Sync {manifest['num_simulations']} simulation cube(s) ({manifest['num_cyclone_events']} cyclone(s))"
    )

    for ckpt_name in ('global_surge_unet_best.pt', 'surge_unet_best.pt'):
        best_chkpt = CHECKPOINTS_DIR/ckpt_name
        if include_best_chkpt and best_chkpt.exists():
            api.upload_file(
                path_or_fileobj = str(best_chkpt),
                path_in_repo = f'checkpoints/{ckpt_name}',
                repo_id = repo_id,
                repo_type = 'dataset',
                commit_message = f"Backup {ckpt_name} weights"
            )
            logging.info(f"Backed up checkpoints/{ckpt_name} to HF dataset.")

    logging.info(f"Archive sync complete -> https://huggingface.co/datasets/{repo_id}")


if __name__ == '__main__':
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else 'status'

    if cmd == 'pull':
        pull_archive()
    elif cmd == 'push':
        push_archive(include_best_chkpt = ('--checkpoints' in sys.argv))
    else:
        print(json.dumps(build_manifest(), indent = 2))
