"""Reproduce the Odisha input correction and pair it to saved per-origin scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

from benchmark_eval import (build_valid_ocean_mask, compute_elevation_metrics_cm, compute_sha256,
                            set_reproducible_seed, verify_and_load_model)
from config import (TRAINING_TENSORS_DIR, UNSTRUCTURED_DIR, PROCESSED_DIR, CHECKPOINTS_DIR,
                    NC_COMP, DomainPatch, MAX_SURGE, MAX_VEL, STD_ATM_PA)
from models.surge_dataset import build_static_geo_np, build_forcing_seq, J2000_EPOCH
from models.surge_unet import RecurrentSurgeUNet
from processing.mesh_interpolator import TensorInterpolator, synthesize_global_velocities

TAG = '20230112'
NAME = f'structured_surge_{TAG}.nc'
ORIGINAL = TRAINING_TENSORS_DIR / NAME
RAW = UNSTRUCTURED_DIR / f'unstructured_surge_{TAG}.nc'
WIND = PROCESSED_DIR / f'wind_{TAG}.nc'
WEIGHTS = CHECKPOINTS_DIR / 'surge_unet_weights_epoch_10.pt'


def prepare(work, out):
    rebuild = work / 'raw_rebuild' / NAME
    paired = work / 'matched' / NAME
    paired.parent.mkdir(parents=True, exist_ok=False)
    if not rebuild.exists():
        TensorInterpolator().interpolate_file(RAW, rebuild, TAG)
    with (xr.open_dataset(ORIGINAL, engine='h5netcdf') as old,
          xr.open_dataset(rebuild, engine='h5netcdf') as new,
          xr.open_dataset(WIND, engine='h5netcdf') as wind,
          xr.open_dataset(RAW, engine='h5netcdf') as raw):
        for ds in (raw, wind, new):
            np.testing.assert_array_equal(ds.time.values, old.time.values)
        for k in ('x', 'y', 'topo', 'msl'):
            np.testing.assert_array_equal(old[k].values, new[k].values)
        for k in ('wind_u', 'wind_v'):
            np.testing.assert_array_equal(old[k].values, wind[k].values)
        e = abs(new.surge_h.values - old.surge_h.values)
        info = dict(raw_rebuild_max_h_difference_m=float(e.max()),
                    spatial_cells_differing_over_1e_5_m=int((e.max(0) > 1e-5).sum()),
                    nearest_ocean_cells=int(new.attrs['nearest_ocean_cells']),
                    raw_velocity_abs_max=[float(abs(raw[k]).max()) for k in ('u-vel', 'v-vel')],
                    old_wind_equals_source_by_index=True,
                    old_pressure_unique_pa=np.unique(old.msl.values).tolist(),
                    spatial_offset_deg={k: float(abs(old[k].values-wind[k].values).max()) for k in ('x','y')})
        # Hold the target, topology and masks fixed. Only replace forcing and inferred currents.
        new['surge_h'] = old.surge_h
        new.surge_h.attrs['units'] = 'm'
        new.attrs.update(target_source='original structured Odisha cube', weather_source='legacy wind, ERA5 inferred',
                         weather_cycle_utc='unknown', scope='exploratory hindcast only')
        del new.attrs['nearest_ocean_cells']
        u, v = synthesize_global_velocities(old.surge_h.values, old.topo.values, new.wind_u.values,
                                            new.wind_v.values, new.msl.values, DomainPatch.from_dataset(old))
        new.surge_u.values = u
        new.surge_v.values = v
        info['matched_minus_original'] = {}
        for k in old.data_vars:
            diff = new[k].values - old[k].values
            info['matched_minus_original'][k] = dict(max_abs=float(abs(diff).max()), rms=float(np.sqrt(np.mean(diff**2))))
        new.to_netcdf(paired, engine='h5netcdf', encoding={k: NC_COMP for k in new.data_vars})
    info['sha256'] = {str(p): compute_sha256(p) for p in (RAW, WIND, ORIGINAL, WEIGHTS, rebuild, paired)}
    (out/'tensor_audit.json').write_text(json.dumps(info, indent=2))


@torch.inference_mode()
def compare(work, out, saved):
    set_reproducible_seed(42)
    device = torch.device('cuda')
    model = RecurrentSurgeUNet().to(device).eval()
    meta = json.loads((saved/'phase1_phase2_manifest.json').read_text())
    if compute_sha256(WEIGHTS) != meta['checkpoint_audit']['sha256']:
        raise ValueError('Different checkpoint')
    verify_and_load_model(model, WEIGHTS, device, allow_adapted_14to19=True)
    rows = pd.read_csv(saved/'window_metrics_all_162.csv').set_index(['start_t', 'lead_hr'])
    if not rows.index.is_unique:
        raise ValueError('Duplicate saved scores')
    paired = work/'matched'/NAME
    hashes = json.loads((out/'tensor_audit.json').read_text())['sha256']
    for p in (paired, ORIGINAL):
        if compute_sha256(p) != hashes[str(p)]:
            raise ValueError(f'Input changed: {p}')
    with xr.open_dataset(paired, engine='h5netcdf') as ds:
        topo, h = ds.topo.values, ds.surge_h.values
        static = torch.from_numpy(build_static_geo_np(topo, DomainPatch.from_dataset(ds)))[None].to(device)
        t = (ds.time.values - J2000_EPOCH) / np.timedelta64(1, 'h')
        fluid = np.stack([h, ds.surge_u.values, ds.surge_v.values], axis=1)
        meteo = torch.from_numpy(np.stack([ds.wind_u.values, ds.wind_v.values,
                                          STD_ATM_PA - ds.msl.values], axis=1)).to(device)
    scale = torch.tensor([MAX_SURGE, MAX_VEL, MAX_VEL], device=device).view(1,3,1,1)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with (out/'paired_correction.csv').open('x') as f:
        writer = csv.writer(f)
        writer.writerow(['start_t', 'lead_hr', 'valid_cells', 'old_rmse_cm', 'corrected_rmse_cm'])
        for st in range(len(t)-24):
            curr = torch.from_numpy(fluid[st:st+1]).to(device) / scale
            hidden = None
            for lead in range(1, 25):
                i = st + lead
                forcing = build_forcing_seq(static, meteo[i-1:i], meteo[i:i+1], float(t[i-1]))
                preds, hidden = model(forcing, curr, hidden_state=hidden, return_hidden=True)
                curr = preds[:, -1]
                valid, _ = build_valid_ocean_mask(topo, h[st], h[i])
                ref = rows.loc[st, lead]
                if ref.t_target != i or ref.valid_ocean_cells != valid.sum():
                    raise ValueError('Pairing mismatch')
                rmse = compute_elevation_metrics_cm(curr[0, 0].cpu().numpy()*MAX_SURGE, h[i], valid)['rmse_cm']
                writer.writerow([st, lead, valid.sum(), ref.model_rmse_cm, rmse])
            f.flush()
            if st % 10 == 0:
                print('Completed origin', st, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['prepare', 'compare'])
    ap.add_argument('work', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--saved', type=Path, default=Path('results/phase1_phase2_20261216T072000Z'))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == 'prepare':
        prepare(args.work, args.out)
    else:
        compare(args.work, args.out, args.saved)
