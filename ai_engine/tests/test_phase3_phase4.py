"""Offline regression tests for Phase 3 Bay of Bengal ingestion & Phase 4 controlled 2x2 metrics."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_eval import CheckpointCompatibilityError, verify_and_load_model
from config import DomainPatch, IN_CHANNELS
from ingestion.bob_cyclone_ingest import build_causal_coastal_grid_from_raw
from models.surge_unet import RecurrentSurgeUNet, checkpoint_payload
from phase3_phase4_eval import compute_decomposed_pde_residuals, compute_storm_surge_residual_metrics
from train import AutoregressivePINNLoss, EXPERIMENT_CONFIGS, validate_strict_cyclone_training_files


def _write_mock_raw_cyclone_nc(
    path: Path,
    patch: DomainPatch,
    n_times: int = 73,
    t2_zeta_bump: float = 0.0,
    dry_coastal_at_t2: bool = False,
) -> None:
    """Writes an offline unstructured ADCIRC + 2D GFS subgrid cube matching bob_cyclone_ingest schema."""
    gx, gy = np.meshgrid(
        np.linspace(patch.lon_min - 0.15, patch.lon_max + 0.15, 22),
        np.linspace(patch.lat_min - 0.15, patch.lat_max + 0.15, 22),
    )
    pts_x = gx.ravel().astype(np.float64)
    pts_y = gy.ravel().astype(np.float64)

    # Carve a concave peninsula/inland corner where no ADCIRC nodes sit so edge-limit masking creates land
    keep = ~((pts_x < patch.center_lon - 0.2) & (pts_y > patch.center_lat + 0.2))
    pts_x = pts_x[keep]
    pts_y = pts_y[keep]
    n_nodes = len(pts_x)

    depth = np.clip(25.0 + 30.0 * (pts_x - patch.lon_min), 3.0, 200.0).astype(np.float32)
    times = pd.date_range('2024-10-22T12:00:00', periods=n_times, freq='h').values
    t_hr = np.arange(n_times, dtype=np.float32)[:, None]

    htp = (0.5 * np.sin(2.0 * np.pi * t_hr / 12.42) + 0.01 * (pts_x - patch.center_lon)[None, :]).astype(np.float32)
    swl = (0.35 * np.exp(-((t_hr - 50.0) / 8.0) ** 2) + 0.02 * (pts_y - patch.center_lat)[None, :]).astype(np.float32)
    zeta = (htp + swl).astype(np.float32)
    u_vel = (0.4 * np.cos(2.0 * np.pi * t_hr / 12.42) + 0.0 * pts_x[None, :]).astype(np.float32)
    v_vel = (0.3 * np.sin(2.0 * np.pi * t_hr / 12.42) + 0.0 * pts_y[None, :]).astype(np.float32)

    if t2_zeta_bump != 0.0 and n_times > 2:
        zeta[2] += t2_zeta_bump
        u_vel[2] += t2_zeta_bump
        swl[2] += t2_zeta_bump
    if dry_coastal_at_t2 and n_times > 2:
        zeta[2, :5] = np.nan
        u_vel[2, :5] = np.nan
        v_vel[2, :5] = np.nan
        swl[2, :5] = np.nan

    gfs_lat = np.linspace(patch.lat_min - 0.75, patch.lat_max + 0.75, 11)
    gfs_lon = np.linspace(patch.lon_min - 0.75, patch.lon_max + 0.75, 11)
    msl = np.full((n_times, len(gfs_lat), len(gfs_lon)), 100500.0, dtype=np.float32)
    msl[:, 5, 5] = 98500.0
    wu = np.full_like(msl, -12.5)
    wv = np.full_like(msl, 8.0)

    attrs = patch.to_attrs()
    attrs.update({
        'event_id': 'NI_dana_20241024_odisha',
        'storm_name': 'Dana',
        'basin': 'NI',
        'date_str': '20241024',
        'is_baseline': 0,
        'event_type': 'cyclone',
        's3_cwl_uri': 's3://noaa-gestofs-pds/stofs_2d_glo.20241022/stofs_2d_glo.t12z.fields.cwl.nc',
        's3_vel_uri': 's3://noaa-gestofs-pds/stofs_2d_glo.20241022/stofs_2d_glo.t12z.fields.cwl.vel.nc',
        'adcirc_cycle_utc': '2024-10-22T12:00:00Z',
        'weather_cycle_utc': '2024-10-22T12:00:00Z',
        'weather_source': 'GFS',
        'elevation_datum': 'Model_MSL_combined_water_level',
    })

    ds = xr.Dataset(
        {
            'zeta': (('time', 'node'), zeta, {'units': 'm'}),
            'u-vel': (('time', 'node'), u_vel, {'units': 'm s-1'}),
            'v-vel': (('time', 'node'), v_vel, {'units': 'm s-1'}),
            'zeta_htp': (('time', 'node'), htp, {'units': 'm'}),
            'zeta_swl': (('time', 'node'), swl, {'units': 'm'}),
            'depth': (('node',), depth, {'units': 'm'}),
            'x': (('node',), pts_x, {'units': 'degrees_east'}),
            'y': (('node',), pts_y, {'units': 'degrees_north'}),
            'msl': (('time', 'gfs_lat', 'gfs_lon'), msl, {'units': 'Pa'}),
            'wind_u': (('time', 'gfs_lat', 'gfs_lon'), wu, {'units': 'm s-1'}),
            'wind_v': (('time', 'gfs_lat', 'gfs_lon'), wv, {'units': 'm s-1'}),
        },
        coords={'time': times, 'node': np.arange(n_nodes), 'gfs_lat': gfs_lat, 'gfs_lon': gfs_lon},
        attrs=attrs,
    )
    ds.to_netcdf(path, engine='h5netcdf')


class TestPhase3Phase4(TestCase):
    def test_causal_per_hour_interpolation_and_strict_validation(self):
        patch = DomainPatch('odisha_ind', 20.0, 86.0, span_deg=2.0, resolution=32)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_a = tmp_dir / 'raw_a.nc'
            raw_b = tmp_dir / 'raw_b.nc'
            out_a = tmp_dir / 'structured_surge_NI_dana_20241024_odisha.nc'
            out_b = tmp_dir / 'structured_surge_b.nc'

            _write_mock_raw_cyclone_nc(raw_a, patch, n_times=73, t2_zeta_bump=0.0, dry_coastal_at_t2=False)
            _write_mock_raw_cyclone_nc(raw_b, patch, n_times=73, t2_zeta_bump=2.5, dry_coastal_at_t2=True)

            build_causal_coastal_grid_from_raw(raw_a, out_a, max_edge_deg=0.22)
            build_causal_coastal_grid_from_raw(raw_b, out_b, max_edge_deg=0.22)

            with xr.open_dataset(out_a, engine='h5netcdf') as da, xr.open_dataset(out_b, engine='h5netcdf') as db:
                # Future perturbation + dry-node change at t=2 must not alter t=0 or t=1
                for var in ('surge_h', 'surge_u', 'surge_v', 'tide_htp', 'surge_residual_h'):
                    np.testing.assert_array_equal(da[var].values[:2], db[var].values[:2])
                # NW concave inland carve-out outside mesh simplices must remain terrestrial land (>= 0)
                self.assertTrue(bool(np.all(da['topo'].values[-1, :3] >= 0.0)))
                self.assertEqual(da.attrs['velocity_is_synthetic_fallback'], 0)
                self.assertEqual(da.attrs['msl_is_fallback_constant'], 0)

            self.assertEqual(validate_strict_cyclone_training_files([out_a]), [])

    def test_matched_2x2_init_parity_and_strict_native_loading(self):
        self.assertEqual(
            set(EXPERIMENT_CONFIGS.keys()),
            {'A_data_no_rollout', 'B_pinn_no_rollout', 'C_data_pushforward', 'D_pinn_pushforward'},
        )
        torch.manual_seed(42)
        m_a = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3, mode='direct')
        torch.manual_seed(42)
        m_d = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3, mode='direct')
        for k, v in m_a.state_dict().items():
            torch.testing.assert_close(v, m_d.state_dict()[k])

        with TemporaryDirectory() as tmp:
            ckpt_native = Path(tmp) / 'native.pt'
            ckpt_legacy14 = Path(tmp) / 'legacy14.pt'
            torch.save(checkpoint_payload(m_a), ckpt_native)
            torch.save(RecurrentSurgeUNet(in_channels=14, out_channels=3, mode='direct').state_dict(), ckpt_legacy14)

            reloaded = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3, mode='direct')
            info = verify_and_load_model(reloaded, ckpt_native, torch.device('cpu'), allow_adapted_14to19=False)
            self.assertEqual(info['weight_mode'], 'strict_native')
            self.assertEqual(info['untrained_zero_padded_params'], 0)
            self.assertEqual(info['checkpoint_param_count'], 7093315)

            with self.assertRaises(CheckpointCompatibilityError):
                verify_and_load_model(reloaded, ckpt_legacy14, torch.device('cpu'), allow_adapted_14to19=False)

    def test_storm_surge_residual_and_decomposed_pde_sum(self):
        mask = np.ones((8, 8), dtype=bool)
        mask[:2, :] = False
        htp = np.full((8, 8), 0.40, dtype=np.float32)
        true_swl = np.full((8, 8), 0.25, dtype=np.float32)
        exact_cwl = htp + true_swl
        shifted_cwl = exact_cwl + 0.10

        m_exact = compute_storm_surge_residual_metrics(exact_cwl, htp, true_swl, mask)
        self.assertAlmostEqual(m_exact['rmse_cm'], 0.0, places=5)
        m_shift = compute_storm_surge_residual_metrics(shifted_cwl, htp, true_swl, mask)
        self.assertAlmostEqual(m_shift['rmse_cm'], 10.0, places=4)
        self.assertAlmostEqual(m_shift['mae_cm'], 10.0, places=4)
        self.assertAlmostEqual(m_shift['bias_cm'], 10.0, places=4)

        torch.manual_seed(7)
        criterion = AutoregressivePINNLoss()
        prev_s = torch.randn(1, 3, 16, 16) * 0.05
        pred_s = prev_s + torch.randn(1, 3, 16, 16) * 0.005
        forces_s = torch.zeros(1, 16, 16, 16)
        forces_s[:, 0] = -0.02  # -160 m depth
        forces_s[:, 4] = 0.34   # sin(lat)
        forces_s[:, 5] = 0.94   # cos(lat)
        dx_row = torch.full((1, 1, 16, 1), 1600.0)
        dy_m = torch.tensor([[[[1700.0]]]])

        total_expected = float(criterion.compute_pde_loss(pred_s, prev_s, forces_s, dx_row, dy_m).item())
        decomp = compute_decomposed_pde_residuals(criterion, pred_s, prev_s, forces_s, dx_row, dy_m)
        recomposed = decomp['mass_mse'] + decomp['mom_x_mse'] + decomp['mom_y_mse'] + 0.01 * decomp['smoothness_mse']
        self.assertAlmostEqual(decomp['total_pde_loss'], total_expected, places=6)
        self.assertAlmostEqual(recomposed, total_expected, places=6)
