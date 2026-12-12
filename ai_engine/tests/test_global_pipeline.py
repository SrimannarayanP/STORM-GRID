# test_global_pipeline.py


from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import math, sys, tempfile, torch, unittest


AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_ENGINE_DIR))


from config import FORCING_CHANNELS, IN_CHANNELS, STD_ATM_PA, DomainPatch
from ingestion.global_catalog import GLOBAL_SEED_CATALOG, WMO_BASINS, get_catalog_events
from ingestion.hf_archive import _repo_configured
from ingestion.live_forecast import synthesize_holland_cyclone_meteo
from models.surge_dataset import build_forcing_seq, build_static_geo_np
from models.surge_unet import RecurrentSurgeUNet, load_checkpoint_flexible
from processing.assimilation_pipeline import GribProcessor
from processing.mesh_interpolator import synthesize_global_velocities
from train import AutoregressivePINNLoss


class TestGlobalCyclonePipeline(unittest.TestCase):

    def test_domain_patch_antimeridian_and_metrics(self):
        # Fiji / Taveuni patch straddling 180 deg Date Line: [177.2, 181.2]
        fiji = DomainPatch(patch_id = 'fiji_dateline', center_lat = -17.8, center_lon = 179.2, span_deg = 4.0, resolution = 64)
        self.assertTrue(fiji.crosses_antimeridian)
        self.assertEqual(fiji.hemisphere, 'SH')

        wrapped = fiji.wrap_lon([179.5, -179.5, 180.5, 359.5])
        np.testing.assert_allclose(wrapped[:3], [179.5, 180.5, 180.5], atol = 1e-4)

        segs = fiji.bbox_segments_wgs84(buffer_deg = 0.05)
        self.assertEqual(len(segs), 2)
        for west, south, east, north in segs:
            self.assertGreaterEqual(west, -180.0)
            self.assertLessEqual(east, 180.0)
            self.assertLess(west, east)
            self.assertLess(south, north)

        # Meridian convergence cos(lat) check: dx at 60N must be ~half of dx at Equator
        eq_patch = DomainPatch('equator', 0.0, 0.0, span_deg = 4.0, resolution = 64)
        hi_patch = DomainPatch('highlat', 60.0, 0.0, span_deg = 4.0, resolution = 64)
        dx_eq, dy_eq = eq_patch.metric_spacings_m()
        dx_hi, dy_hi = hi_patch.metric_spacings_m()
        self.assertAlmostEqual(dy_eq, dy_hi, delta = 1.0)
        self.assertAlmostEqual(float(np.mean(dx_hi))/float(np.mean(dx_eq)), 0.5, delta = 0.02)

        # Exact Coriolis antisymmetry f(+lat) == -f(-lat)
        nh = DomainPatch('nh', 25.0, -80.0, span_deg = 4.0, resolution = 64)
        sh = DomainPatch('sh', -25.0, -80.0, span_deg = 4.0, resolution = 64)
        np.testing.assert_allclose(nh.coriolis_f(), -sh.coriolis_f()[::-1], rtol = 1e-5, atol = 1e-7)

    def test_global_catalog_coverage_and_hf_config(self):
        basins_present = {e.basin for e in GLOBAL_SEED_CATALOG}
        self.assertEqual(basins_present, set(WMO_BASINS.keys()))
        self.assertTrue(any(e.hemisphere == 'NH' for e in GLOBAL_SEED_CATALOG))
        self.assertTrue(any(e.hemisphere == 'SH' for e in GLOBAL_SEED_CATALOG))
        self.assertTrue(any(e.patch.crosses_antimeridian for e in GLOBAL_SEED_CATALOG))
        self.assertTrue(any(e.patch.center_lat > 60.0 for e in GLOBAL_SEED_CATALOG))

        subset_12 = get_catalog_events(max_events = 12)
        self.assertEqual(len({e.basin for e in subset_12}), 6)
        self.assertTrue(_repo_configured('SrimanNar/global-cyclone-surge'))

    def test_coastline_agnostic_poisson_all_four_orientations(self):
        res = 32
        patch = DomainPatch('equator_box', 0.0, 10.0, span_deg = 2.0, resolution = res)

        # Uniformly rising tide dzeta/dt > 0 across 4 hours, zero wind, uniform 1013.25 hPa pressure
        t_hours = np.arange(4, dtype = np.float32)[:, None, None]*0.25 # +0.25 m/hr rise
        zeros_met = np.zeros((4, res, res), dtype = np.float32)
        flat_msl = np.full((4, res, res), STD_ATM_PA, dtype = np.float32)

        # 1. Land in North (top rows >= 24 dry), Open Ocean in South -> must flow Northward (v > 0)
        topo_north = np.full((res, res), -50.0, dtype = np.float32)
        topo_north[24:, :] = 15.0
        h_north = np.where(topo_north[None] < 0, t_hours, 0.0)
        _, v_n = synthesize_global_velocities(h_north, topo_north, zeros_met, zeros_met, flat_msl, patch)
        self.assertGreater(float(np.mean(v_n[1:3, 4:20, 8:24])), 1e-4)

        # 2. Land in South (bottom rows < 8 dry), Open Ocean in North -> must flow Southward (v < 0)
        topo_south = np.full((res, res), -50.0, dtype = np.float32)
        topo_south[:8, :] = 15.0
        h_south = np.where(topo_south[None] < 0, t_hours, 0.0)
        _, v_s = synthesize_global_velocities(h_south, topo_south, zeros_met, zeros_met, flat_msl, patch)
        self.assertLess(float(np.mean(v_s[1:3, 12:28, 8:24])), -1e-4)

        # 3. Land in East (right cols >= 24 dry, e.g. West Florida / Myanmar), Open Ocean in West -> must flow Eastward (u > 0)
        topo_east = np.full((res, res), -50.0, dtype = np.float32)
        topo_east[:, 24:] = 15.0
        h_east = np.where(topo_east[None] < 0, t_hours, 0.0)
        u_e, _ = synthesize_global_velocities(h_east, topo_east, zeros_met, zeros_met, flat_msl, patch)
        self.assertGreater(float(np.mean(u_e[1:3, 8:24, 4:20])), 1e-4)

        # 4. Land in West (left cols < 8 dry, e.g. US East Coast / Japan), Open Ocean in East -> must flow Westward (u < 0)
        topo_west = np.full((res, res), -50.0, dtype = np.float32)
        topo_west[:, :8] = 15.0
        h_west = np.where(topo_west[None] < 0, t_hours, 0.0)
        u_w, _ = synthesize_global_velocities(h_west, topo_west, zeros_met, zeros_met, flat_msl, patch)
        self.assertLess(float(np.mean(u_w[1:3, 8:24, 12:28])), -1e-4)

    def test_coriolis_ekman_hemisphere_deflection(self):
        res = 32
        topo_open = np.full((res, res), -100.0, dtype = np.float32)
        h_zero = np.zeros((3, res, res), dtype = np.float32)
        wu_zero = np.zeros((3, res, res), dtype = np.float32)
        wv_north = np.full((3, res, res), 25.0, dtype = np.float32) # Pure northward wind
        msl_flat = np.full((3, res, res), STD_ATM_PA, dtype = np.float32)

        nh_patch = DomainPatch('nh_open', 25.0, -70.0, span_deg = 2.0, resolution = res)
        sh_patch = DomainPatch('sh_open', -25.0, 70.0, span_deg = 2.0, resolution = res)

        u_nh, _ = synthesize_global_velocities(h_zero, topo_open, wu_zero, wv_north, msl_flat, nh_patch)
        u_sh, _ = synthesize_global_velocities(h_zero, topo_open, wu_zero, wv_north, msl_flat, sh_patch)

        # Northward wind deflects RIGHT (East, u > 0) in NH and LEFT (West, u < 0) in SH
        self.assertGreater(float(np.mean(u_nh)), 0.02)
        self.assertLess(float(np.mean(u_sh)), -0.02)
        self.assertAlmostEqual(float(np.mean(u_nh)), -float(np.mean(u_sh)), delta = 1e-3)

    def test_longitudinal_tidal_invariance_and_19ch_pinn(self):
        res = 64
        p_zero = DomainPatch('lon0', 20.0, 0.0, span_deg = 4.0, resolution = res)
        p_east15 = DomainPatch('lon15', 20.0, 15.0, span_deg = 4.0, resolution = res)
        topo = np.full((res, res), -200.0, dtype = np.float32)

        g0 = torch.from_numpy(build_static_geo_np(topo, p_zero)).unsqueeze(0)
        g15 = torch.from_numpy(build_static_geo_np(topo, p_east15)).unsqueeze(0)
        m_zero = torch.zeros((1, 3, res, res), dtype = torch.float32)

        # +15 deg East is 1 solar hour ahead: S2 harmonic (channels 10 & 11) at (lon=15E, t=99h) must equal (lon=0E, t=100h)
        f_lon0 = build_forcing_seq(g0, m_zero, m_zero, t0_hr = 100.0, sub_steps_per_hr = 4)
        f_lon15 = build_forcing_seq(g15, m_zero, m_zero, t0_hr = 99.0, sub_steps_per_hr = 4)
        self.assertEqual(list(f_lon0.shape), [1, 4, FORCING_CHANNELS, res, res])
        torch.testing.assert_close(f_lon0[:, :, 10:12], f_lon15[:, :, 10:12], atol = 1e-5, rtol = 1e-4)

        # Mixed-hemisphere batch (NH Tampa + SH Mozambique) through RecurrentSurgeUNet + Spherical AutoregressivePINNLoss
        sh_moz = DomainPatch('moz', -18.0, 36.9, span_deg = 4.0, resolution = res)
        g_moz = torch.from_numpy(build_static_geo_np(topo, sh_moz)).unsqueeze(0)
        batch_geo = torch.cat([g0, g_moz], dim = 0)
        batch_m0 = torch.randn(2, 3, res, res)
        batch_m1 = torch.randn(2, 3, res, res)
        f_batch = build_forcing_seq(batch_geo, batch_m0, batch_m1, torch.tensor([100.0, 250.0]), sub_steps_per_hr = 3)

        dx0, dy0 = p_zero.metric_spacings_m()
        dx1, dy1 = sh_moz.metric_spacings_m()
        dx_batch = torch.from_numpy(np.stack([dx0[None], dx1[None]], axis = 0))
        dy_batch = torch.tensor([[[[dy0]]], [[[dy1]]]], dtype = torch.float32)

        model = RecurrentSurgeUNet(in_channels = IN_CHANNELS, out_channels = 3)
        init_fluid = torch.zeros(2, 3, res, res)
        pred_seq = model(f_batch, init_fluid)
        criterion = AutoregressivePINNLoss(dt = 1200.0)
        pde_loss = criterion.compute_pde_loss(pred_seq[:, 0], init_fluid, f_batch[:, 0], dx_batch, dy_batch)
        self.assertTrue(torch.isfinite(pde_loss).item())
        pde_loss.backward()

        # Verify 14ch -> 19ch legacy checkpoint adaptation
        legacy_model = RecurrentSurgeUNet(in_channels = 14, out_channels = 3)
        with tempfile.TemporaryDirectory() as tmpd:
            legacy_pt = Path(tmpd)/'legacy_14ch.pt'
            torch.save(legacy_model.state_dict(), legacy_pt)
            msg = load_checkpoint_flexible(model, legacy_pt, torch.device('cpu'))
            self.assertIn('adapted-14ch->19ch', msg)

    def test_holland_cyclone_hemisphere_rotation_and_grib_regrid(self):
        nh = DomainPatch('nh_vortex', 22.0, -85.0, span_deg = 4.0, resolution = 64)
        sh = DomainPatch('sh_vortex', -22.0, 150.0, span_deg = 4.0, resolution = 64)

        wu_n, wv_n, msl_n, _ = synthesize_holland_cyclone_meteo(nh, forecast_hrs = 4, vmax_ms = 55.0)
        wu_s, wv_s, msl_s, _ = synthesize_holland_cyclone_meteo(sh, forecast_hrs = 4, vmax_ms = 55.0)

        self.assertLess(float(np.min(msl_n)), 96000.0)
        self.assertLess(float(np.min(msl_s)), 96000.0)

        # Relative vertical vorticity zeta_z = dv/dx - du/dy around storm core: >0 (CCW) in NH, <0 (CW) in SH
        vort_nh = np.gradient(wv_n[2], axis = 1) - np.gradient(wu_n[2], axis = 0)
        vort_sh = np.gradient(wv_s[2], axis = 1) - np.gradient(wu_s[2], axis = 0)
        self.assertGreater(float(np.mean(vort_nh[16:48, 16:48])), 0.1)
        self.assertLess(float(np.mean(vort_sh[16:48, 16:48])), -0.1)

        # Test GribProcessor regridding from [0, 360] GFS longitudes onto a Western Hemisphere patch (-82.7W = 277.3E)
        tampa = DomainPatch('tampa_test', 27.6, -82.7, span_deg = 4.0, resolution = 32)
        with tempfile.TemporaryDirectory() as tmpd:
            src_nc = Path(tmpd)/'mock_gfs_0_360.nc'
            lats = np.linspace(24.0, 32.0, 17, dtype = np.float32)
            lons_0_360 = np.linspace(273.0, 282.0, 19, dtype = np.float32)
            times = pd.date_range('2025-10-01', periods = 3, freq = '1h').values
            ds_mock = xr.Dataset(
                {
                    'u10': (['time', 'latitude', 'longitude'], np.full((3, 17, 19), -18.0, dtype = np.float32)),
                    'v10': (['time', 'latitude', 'longitude'], np.full((3, 17, 19), 22.0, dtype = np.float32)),
                    'prmsl': (['time', 'latitude', 'longitude'], np.full((3, 17, 19), 98500.0, dtype = np.float32)),
                },
                coords = {'time': times, 'latitude': lats, 'longitude': lons_0_360}
            )
            ds_mock.to_netcdf(src_nc, engine = 'h5netcdf')

            proc = GribProcessor(src_nc)
            regridded = proc.regrid_to_patch(proc.load_dataset(), tampa)
            self.assertEqual(regridded['wind_u'].shape, (3, 32, 32))
            self.assertAlmostEqual(float(regridded['msl'].mean()), 98500.0, delta = 1.0)


if __name__ == '__main__':
    unittest.main()
