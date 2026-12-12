# hf_archive.py


from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

import json, logging, sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import CHECKPOINTS_DIR, DATA_DIR, HF_DATASET_REPO, MANIFEST_PATH, PROCESSED_DIR, RAW_DIR, TRAINING_TENSORS_DIR, UNSTRUCTURED_DIR, DomainPatch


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


def build_manifest() -> dict:
    """Scans local data dirs & writes a global multi-basin JSON catalog of all archived storm cubes."""

    unstructured_map = {p.stem.replace('unstructured_surge_', ''): p for p in sorted(UNSTRUCTURED_DIR.glob('unstructured_surge_*.nc'))}
    structured_map = {p.stem.replace('structured_surge_', ''): p for p in sorted(TRAINING_TENSORS_DIR.glob('structured_surge_*.nc'))}
    all_tags = sorted(set(unstructured_map.keys()) | set(structured_map.keys()))

    storms = {}
    basin_summary: dict[str, int] = {}
    hemisphere_summary = {'NH': 0, 'SH': 0}

    for event_tag in all_tags:
        nc_path = structured_map.get(event_tag) or unstructured_map.get(event_tag)
        zeta_var = 'surge_h' if event_tag in structured_map else 'zeta'

        with xr.open_dataset(nc_path, engine = 'h5netcdf') as ds:
            patch = DomainPatch.from_dataset(ds)
            basin = str(ds.attrs.get('basin', event_tag.split('_')[0] if '_' in event_tag else 'NI')).upper()
            t_vals = ds['time'].values
            peak_m = float(np.nanmax(ds[zeta_var].values))

            max_wind_ms = None
            if 'wind_u' in ds.data_vars and 'wind_v' in ds.data_vars:
                w_mag = np.sqrt(ds['wind_u'].values**2 + ds['wind_v'].values**2)
                max_wind_ms = round(float(np.nanmax(w_mag)), 2)

            min_msl_hpa = None
            if 'msl' in ds.data_vars:
                min_msl_hpa = round(float(np.nanmin(ds['msl'].values))/100.0, 2)

        basin_summary[basin] = basin_summary.get(basin, 0) + 1
        hemisphere_summary[patch.hemisphere] = hemisphere_summary.get(patch.hemisphere, 0) + 1

        storms[event_tag] = {
            'basin': basin,
            'hemisphere': patch.hemisphere,
            'patch_id': patch.patch_id,
            'center_lat': patch.center_lat,
            'center_lon': patch.center_lon,
            'timesteps': int(len(t_vals)),
            't_start': str(t_vals[0]),
            't_end': str(t_vals[-1]),
            'peak_water_level_m': round(peak_m, 4),
            'max_wind_ms': max_wind_ms,
            'min_pressure_hpa': min_msl_hpa,
            'has_raw_unstructured': event_tag in unstructured_map,
            'has_meteo_forcing': (PROCESSED_DIR/f'meteo_{event_tag}.nc').exists() or (PROCESSED_DIR/f'wind_{event_tag}.nc').exists(),
            'has_structured_tensor': event_tag in structured_map
        }

    static_files = sorted({p.name for p in list(RAW_DIR.glob('*.tif')) + list(RAW_DIR.glob('*.nc'))})

    manifest = {
        'updated_utc': datetime.now(timezone.utc).isoformat(),
        'num_storms': len(storms),
        'basins': basin_summary,
        'hemispheres': hemisphere_summary,
        'static_layers': static_files,
        'storms': storms
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent = 2))

    logging.info(f"Updated manifest.json ({len(storms)} global storm(s) catalogued across basins {basin_summary}).")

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

    logging.info(f"Uploading {manifest['num_storms']} global storm(s) to private HF dataset '{repo_id}'...")

    api.upload_folder(
        folder_path = str(DATA_DIR),
        repo_id = repo_id,
        repo_type = 'dataset',
        allow_patterns = ARCHIVE_PATTERNS,
        commit_message = f"Sync {manifest['num_storms']} global multi-basin cyclone surge cube(s)"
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
