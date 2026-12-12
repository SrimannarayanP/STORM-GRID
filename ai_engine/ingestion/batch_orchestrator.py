# batch_orchestrator.py


from pathlib import Path

import numpy as np
import xarray as xr

import argparse, concurrent.futures, gc, logging, multiprocessing, s3fs, sys, warnings


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import BLACKLIST_PATH, NC_COMP, UNSTRUCTURED_DIR
from ingestion.global_catalog import StormEvent, find_event, get_catalog_events, sync_ibtracs_catalog
from ingestion.hf_archive import pull_archive


warnings.filterwarnings('ignore')

logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(processName)s] - %(message)s")


BUCKET_NAME = 'noaa-gestofs-pds'

BBOX_BUFFER_DEG = 0.30 # Pad regional slice so Delaunay triangulation covers all 4 corners of any DomainPatch without edge artifacts.
MAX_STORMS = 12

S3_CONFIG = {'connect_timeout': 30, 'read_timeout': 300, 'retries': {'max_attempts': 10, 'mode': 'adaptive'}}
CLIENT_KWARGS = {'region_name': 'us-east-1', 'endpoint_url': 'https://s3.us-east-1.amazonaws.com'}

# Global unstructured ADCIRC model prefixes in s3://noaa-gestofs-pds/ (excludes US-only estofs for global basin coverage)
GLOBAL_S3_PREFIXES = ('stofs_2d_glo.', 'gestofs.')


def discover_available_s3_events(bucket_name: str, candidate_events: list[StormEvent], blacklisted_keys: set[str]) -> list[tuple[StormEvent, str]]:
    """Probes target global storm date prefixes directly on S3 without root-bucket pagination timeouts."""

    fs = s3fs.S3FileSystem(anon = True, config_kwargs = S3_CONFIG, client_kwargs = CLIENT_KWARGS)

    logging.info(f"Probing {len(candidate_events)} global storm event(s) in s3://{bucket_name}/...")

    date_to_s3_dir: dict[str, str | None] = {}
    discovered: list[tuple[StormEvent, str]] = []

    for ev in candidate_events:
        if ev.event_id in blacklisted_keys or ev.date_str in blacklisted_keys:
            continue

        if ev.date_str not in date_to_s3_dir:
            matched_dir = None

            for prefix in GLOBAL_S3_PREFIXES:
                candidate_dir = f"{bucket_name}/{prefix}{ev.date_str}"

                try:
                    if fs.exists(candidate_dir):
                        matched_dir = candidate_dir
                        break
                except Exception as probe_err:
                    logging.warning(f"S3 probe warning on {candidate_dir}: {probe_err}")

            date_to_s3_dir[ev.date_str] = matched_dir

        s3_dir = date_to_s3_dir[ev.date_str]

        if s3_dir:
            discovered.append((ev, s3_dir))

    return discovered


def _select_cwl_and_vel_files(files: list[str]) -> tuple[str | None, str | None]:
    """Selects the hourly water-level (cwl) NetCDF & optional companion barotropic velocity (cwl.vel) NetCDF."""

    nc_all = sorted(f for f in files if f.endswith('.nc') and 'max' not in f and 'points' not in f)

    cwl_candidates = [f for f in nc_all if 'fields.cwl' in f and 'vel' not in f]
    if not cwl_candidates:
        cwl_candidates = [f for f in nc_all if 'cwl' in f and 'vel' not in f]

    vel_candidates = [f for f in nc_all if 'fields.cwl.vel' in f or ('cwl' in f and 'vel' in f)]

    cwl_file = cwl_candidates[0] if cwl_candidates else None
    vel_file = vel_candidates[0] if vel_candidates else None

    return cwl_file, vel_file


def process_storm_tensor(event: StormEvent, s3_dir_path: str, output_dir: Path) -> tuple[str, str, str]:
    """Streams, wraps longitudes across +/-180 deg, slices regional ADCIRC nodes over HTTP range requests & saves NetCDF."""

    output_path = output_dir/f'unstructured_surge_{event.event_id}.nc'
    legacy_path = output_dir/f'unstructured_surge_{event.date_str}.nc'

    if output_path.exists() or (event.patch.patch_id == 'odisha_ind' and legacy_path.exists()):

        return 'SKIPPED', event.event_id, f"Skipped {event.event_id} (Already exists)"

    try:
        fs = s3fs.S3FileSystem(anon = True, default_block_size = 8*1024*1024, config_kwargs = S3_CONFIG, client_kwargs = CLIENT_KWARGS)

        try:
            files = fs.find(s3_dir_path)
        except FileNotFoundError:

            return 'FAILED', event.event_id, f"Failed {event.event_id}: Dir not found in S3 ({s3_dir_path})."
        except Exception as e:

            return 'FAILED', event.event_id, f"Failed {event.event_id}: AWS Network Timeout/Err - {e}"

        target_cwl_file, target_vel_file = _select_cwl_and_vel_files(files)

        if not target_cwl_file:

            return 'FAILED', event.event_id, f"Failed {event.event_id}: No time-series (cwl) NetCDF found in {s3_dir_path}."

        patch = event.patch

        logging.info(f"[{event.event_id} | {event.basin} | {patch.hemisphere}] Streaming slice from s3://{target_cwl_file}...")

        with fs.open(target_cwl_file, 'rb') as f:
            with xr.open_dataset(f, engine = 'h5netcdf', drop_variables = ['nvel', 'nope', 'nbou', 'element']) as ds:
                if 'time' not in ds.dims:

                    return 'FAILED', event.event_id, f"Failed {event.event_id}: Dataset lacks time dim."

                if 'zeta' not in ds.data_vars:

                    return 'FAILED', event.event_id, f"Failed {event.event_id}: File lacks hourly 'zeta'. Found: {list(ds.data_vars.keys())}"

                raw_x = ds['x'].values
                raw_y = ds['y'].values

                # Antimeridian-safe wrapping around patch.center_lon so patches near +/-180 deg or Western Hemisphere slice cleanly
                wrapped_x = patch.wrap_lon(raw_x)
                mask = (
                    (wrapped_x >= patch.lon_min - BBOX_BUFFER_DEG)
                    & (wrapped_x <= patch.lon_max + BBOX_BUFFER_DEG)
                    & (raw_y >= patch.lat_min - BBOX_BUFFER_DEG)
                    & (raw_y <= patch.lat_max + BBOX_BUFFER_DEG)
                )
                node_indices = np.flatnonzero(mask)

                if len(node_indices) < 80:

                    return 'FAILED', event.event_id, f"Failed {event.event_id}: Insufficient regional ocean nodes ({len(node_indices)} found)"

                pts_x = wrapped_x[node_indices].astype(np.float64)
                pts_y = raw_y[node_indices].astype(np.float64)

                del raw_x, raw_y, wrapped_x, mask

                node_dim = ds['x'].dims[0]
                time_series = ds['time'].values
                masked_zeta = ds['zeta'].isel({node_dim: node_indices}).values.astype(np.float32)
                # Filter unmasked dry-node sentinel values (e.g. -99999m)
                masked_zeta = np.where(np.abs(masked_zeta) > 50.0, np.nan, masked_zeta)

                has_inline_vel = ('u-vel' in ds.data_vars) and ('v-vel' in ds.data_vars)
                if has_inline_vel:
                    masked_u = ds['u-vel'].isel({node_dim: node_indices}).values.astype(np.float32)
                    masked_v = ds['v-vel'].isel({node_dim: node_indices}).values.astype(np.float32)
                else:
                    masked_u = np.zeros_like(masked_zeta, dtype = np.float32)
                    masked_v = np.zeros_like(masked_zeta, dtype = np.float32)

        # Pull true ADCIRC depth-averaged velocities from companion fields.cwl.vel.nc when published alongside fields.cwl.nc
        if (not has_inline_vel) and target_vel_file:
            try:
                with fs.open(target_vel_file, 'rb') as vf:
                    with xr.open_dataset(vf, engine = 'h5netcdf', drop_variables = ['nvel', 'nope', 'nbou', 'element']) as vds:
                        if 'u-vel' in vds.data_vars and 'v-vel' in vds.data_vars:
                            v_node_dim = vds['u-vel'].dims[-1]
                            u_raw = vds['u-vel'].isel({v_node_dim: node_indices}).values.astype(np.float32)
                            v_raw = vds['v-vel'].isel({v_node_dim: node_indices}).values.astype(np.float32)
                            t_min = min(masked_zeta.shape[0], u_raw.shape[0])
                            masked_u[:t_min] = np.where(np.abs(u_raw[:t_min]) > 25.0, 0.0, np.nan_to_num(u_raw[:t_min], nan = 0.0))
                            masked_v[:t_min] = np.where(np.abs(v_raw[:t_min]) > 25.0, 0.0, np.nan_to_num(v_raw[:t_min], nan = 0.0))
            except Exception as vel_err:
                logging.info(f"[{event.event_id}] Companion vel slice unavailable ({vel_err}); mesh_interpolator will solve Poisson+Ekman currents.")

        masked_u = np.where(np.abs(masked_u) > 25.0, 0.0, np.nan_to_num(masked_u, nan = 0.0))
        masked_v = np.where(np.abs(masked_v) > 25.0, 0.0, np.nan_to_num(masked_v, nan = 0.0))

        processed_ds = xr.Dataset(
            {
                'zeta': (['time', 'node'], masked_zeta),
                'u-vel': (['time', 'node'], masked_u),
                'v-vel': (['time', 'node'], masked_v),
                'x': (['node'], pts_x),
                'y': (['node'], pts_y),
            },
            coords = {'time': time_series},
            attrs = event.to_metadata()
        )

        processed_ds.to_netcdf(output_path, engine = 'h5netcdf', encoding = {v: NC_COMP for v in processed_ds.data_vars})

        gc.collect()

        return 'SUCCESS', event.event_id, f"Success {event.event_id} [{event.basin}/{patch.hemisphere}] ({len(node_indices)} regional nodes)"
    except Exception as e:

        return 'FAILED', event.event_id, f"Failed {event.event_id}: {e}"


def parse_cli_args():
    parser = argparse.ArgumentParser(description = "Streams global multi-basin cyclone surge tensors from NOAA STOFS-2D-Global S3.")
    parser.add_argument('max_storms', nargs = '?', type = int, default = MAX_STORMS, help = "Max global storm events to extract in this batch.")
    parser.add_argument('--basins', nargs = '+', default = None, help = "Optional WMO basin filter(s): NA EP WP NI SI SP.")
    parser.add_argument('--event', type = str, default = None, help = "Extract a single specific storm name or event_id.")
    parser.add_argument('--sync-ibtracs', action = 'store_true', help = "Refresh storm list from NOAA IBTrACS before S3 discovery.")
    parser.add_argument('--workers', type = int, default = 2, help = "Parallel S3 worker processes.")

    return parser.parse_args()


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force = True)

    args = parse_cli_args()

    pull_archive()

    if args.sync_ibtracs:
        sync_ibtracs_catalog()

    if args.event:
        matched = find_event(args.event)
        if not matched:
            logging.error(f"No event matching '{args.event}' found in global catalog.")
            raise SystemExit(1)

        candidates = [matched]
    else:
        candidates = get_catalog_events(basins = args.basins, include_baselines = True, max_events = args.max_storms)

    if BLACKLIST_PATH.exists():
        blacklisted_keys = {line.strip() for line in BLACKLIST_PATH.read_text().splitlines() if line.strip()}
    else:
        blacklisted_keys = set()

    target_items = discover_available_s3_events(BUCKET_NAME, candidates, blacklisted_keys)

    logging.info(f"Valid S3 global events discovered: {len(target_items)} | Blacklisted entries: {len(blacklisted_keys)}")

    if not target_items:
        logging.warning("No matching un-blacklisted S3 storm prefixes discovered. Exiting.")
        raise SystemExit(0)

    logging.info(f"Initiating multi-basin extraction for {len(target_items)} global storm tensor(s)...")

    success_count = fail_count = 0
    new_fails: list[str] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers = args.workers, max_tasks_per_child = 5) as executor:
        futures = {executor.submit(process_storm_tensor, ev, s3_path, UNSTRUCTURED_DIR): ev for ev, s3_path in target_items}

        for future in concurrent.futures.as_completed(futures):
            ev = futures[future]

            try:
                status, eid, msg = future.result()

                if status in ('SUCCESS', 'SKIPPED'):
                    logging.info(msg)
                    success_count += 1
                else:
                    logging.warning(msg)
                    fail_count += 1
                    new_fails.append(eid)
            except Exception as e:
                logging.error(f"Worker crashed on {ev.event_id}: {e}")
                fail_count += 1
                new_fails.append(ev.event_id)

    if new_fails:
        with open(BLACKLIST_PATH, 'a') as f:
            for fid in new_fails:
                f.write(f'{fid}\n')

        logging.info(f"Appended {len(new_fails)} failed event_id(s) to {BLACKLIST_PATH.name}.")

    logging.info(f"Global batch extraction complete. Success: {success_count} | Failed: {fail_count}")
