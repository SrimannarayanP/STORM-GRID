# test_eval_benchmark.py
"""Unit tests for reproducible paired surge evaluation, masking, leakage, timestamp alignment, and weight checks."""

from pathlib import Path

import math
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch
import xarray as xr

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_ENGINE_DIR))

from benchmark_eval import (
    CheckpointCompatibilityError,
    NonFinitePredictionError,
    aggregate_storm_equal_summary,
    build_valid_ocean_mask,
    check_split_storm_overlap,
    compute_elevation_metrics_cm,
    compute_relative_rmse_reduction_pct,
    run_paired_window_rollout,
    validate_hourly_timestamps,
    verify_and_load_model,
)
from config import IN_CHANNELS, STD_ATM_PA, DomainPatch
from ingestion.global_catalog import split_by_canonical_storm_id
from models.surge_unet import RecurrentSurgeUNet
from phase1_phase2_eval import compute_window_peak_metrics, fit_predict_causal_harmonic_tide
from processing import mesh_interpolator
from train import resolve_experiment_config, validate_strict_cyclone_training_files


def _write_synthetic_storm_nc(
    out_path: Path,
    times: pd.DatetimeIndex,
    patch: DomainPatch,
    attrs_extra: dict | None = None,
) -> None:
    res = patch.resolution
    lat_1d, lon_1d = patch.grid_1d()
    nt = len(times)

    topo = np.full((res, res), -20.0, dtype=np.float32)
    topo[:4, :] = 10.0  # Dry land strip

    surge_h = np.zeros((nt, res, res), dtype=np.float32)
    for ti in range(nt):
        surge_h[ti, 4:, :] = 0.25 * math.sin(2.0 * math.pi * ti / 12.0)

    attrs = patch.to_attrs()
    if attrs_extra:
        attrs.update(attrs_extra)

    ds = xr.Dataset(
        {
            'topo': (['y', 'x'], topo),
            'surge_h': (['time', 'y', 'x'], surge_h),
            'surge_u': (['time', 'y', 'x'], np.zeros((nt, res, res), dtype=np.float32)),
            'surge_v': (['time', 'y', 'x'], np.zeros((nt, res, res), dtype=np.float32)),
            'wind_u': (['time', 'y', 'x'], np.full((nt, res, res), 5.0, dtype=np.float32)),
            'wind_v': (['time', 'y', 'x'], np.full((nt, res, res), -2.0, dtype=np.float32)),
            'msl': (['time', 'y', 'x'], np.full((nt, res, res), STD_ATM_PA, dtype=np.float32)),
        },
        coords={'time': times.values, 'y': (['y'], lat_1d), 'x': (['x'], lon_1d)},
        attrs=attrs,
    )
    ds.to_netcdf(out_path, engine='h5netcdf')


class TestEvalBenchmark(unittest.TestCase):

    def test_identical_arrays_zero_error(self):
        ref = np.array([[0.12, -0.35], [0.44, 0.0]], dtype=np.float32)
        pred = ref.copy()
        mask = np.ones((2, 2), dtype=bool)
        res = compute_elevation_metrics_cm(pred, ref, mask)
        self.assertEqual(res['rmse_cm'], 0.0)
        self.assertEqual(res['mae_cm'], 0.0)
        self.assertEqual(res['bias_cm'], 0.0)
        self.assertEqual(res['n_valid_cells'], 4)

    def test_constant_0p10m_offset_gives_10cm(self):
        ref = np.array([[0.2, -0.5], [1.1, -0.1]], dtype=np.float32)
        mask = np.ones((2, 2), dtype=bool)

        pos = compute_elevation_metrics_cm(ref + 0.10, ref, mask)
        self.assertAlmostEqual(pos['rmse_cm'], 10.0, places=5)
        self.assertAlmostEqual(pos['mae_cm'], 10.0, places=5)
        self.assertAlmostEqual(pos['bias_cm'], 10.0, places=5)

        neg = compute_elevation_metrics_cm(ref - 0.10, ref, mask)
        self.assertAlmostEqual(neg['rmse_cm'], 10.0, places=5)
        self.assertAlmostEqual(neg['mae_cm'], 10.0, places=5)
        self.assertAlmostEqual(neg['bias_cm'], -10.0, places=5)

    def test_masked_land_and_wet_dry_exclusion(self):
        topo = np.array([[5.0, -0.2], [-10.0, -10.0]], dtype=np.float32)
        ref_t0 = np.array([[999.0, -0.30], [0.20, 0.40]], dtype=np.float32)  # (0,0)=land, (0,1)=dry intertidal (H=-0.1<=0.05)
        ref_t1 = np.array([[np.nan, 0.10], [0.30, 0.50]], dtype=np.float32)
        pred_t1 = np.array([[np.nan, 50.0], [0.30, 0.50]], dtype=np.float32)  # Huge error on (0,1), NaN on land (0,0)

        valid_mask, counts = build_valid_ocean_mask(topo, ref_t0, ref_t1, dry_tolerance_m=0.05)
        self.assertEqual(counts['static_ocean_cells'], 3)
        self.assertEqual(counts['valid_ocean_cells'], 2)
        self.assertEqual(counts['excluded_dry_intertidal_cells'], 1)

        res = compute_elevation_metrics_cm(pred_t1, ref_t1, valid_mask)
        self.assertEqual(res['rmse_cm'], 0.0)
        self.assertEqual(res['mae_cm'], 0.0)

    def test_invalid_nonfinite_ocean_predictions_fail(self):
        topo = np.full((2, 2), -20.0, dtype=np.float32)
        ref = np.zeros((2, 2), dtype=np.float32)
        valid_mask, _ = build_valid_ocean_mask(topo, ref, ref)

        pred_nan = np.zeros((2, 2), dtype=np.float32)
        pred_nan[1, 1] = np.nan
        with self.assertRaises(NonFinitePredictionError):
            compute_elevation_metrics_cm(pred_nan, ref, valid_mask)

        pred_inf = np.zeros((2, 2), dtype=np.float32)
        pred_inf[0, 1] = np.inf
        with self.assertRaises(NonFinitePredictionError):
            compute_elevation_metrics_cm(pred_inf, ref, valid_mask)

    def test_zero_persistence_denominator_undefined(self):
        red = compute_relative_rmse_reduction_pct(model_rmse_cm=5.0, persistence_rmse_cm=0.0)
        self.assertTrue(math.isnan(red))

    def test_storm_overlap_and_alias_detection(self):
        with tempfile.TemporaryDirectory() as tmpd:
            d = Path(tmpd)
            times = pd.date_range('2023-01-12', periods=4, freq='1h')
            patch_od = DomainPatch('odisha_ind', 20.0, 86.0, span_deg=4.0, resolution=16)
            patch_moz = DomainPatch('quelimane_moz', -18.0, 36.9, span_deg=4.0, resolution=16)

            f_legacy = d / 'structured_surge_20230112.nc'
            f_alias = d / 'structured_surge_NI_tide_20230112_odisha.nc'
            f_fred1 = d / 'structured_surge_SI_freddy_20230224_vilankulo.nc'
            f_fred2 = d / 'structured_surge_SI_freddy_20230311_quelimane.nc'
            f_unk = d / 'structured_surge_mystery_case.nc'

            _write_synthetic_storm_nc(f_legacy, times, patch_od)
            _write_synthetic_storm_nc(f_alias, times, patch_od)
            _write_synthetic_storm_nc(f_fred1, times, patch_moz)
            _write_synthetic_storm_nc(f_fred2, times, patch_moz)
            _write_synthetic_storm_nc(f_unk, times, patch_od)

            rep = check_split_storm_overlap([f_legacy, f_fred1], [f_alias, f_fred2, f_unk])
            self.assertTrue(rep['has_storm_leakage'])
            self.assertIn('NI_calmtide_2023', rep['overlapping_canonical_storms'])
            self.assertIn('SI_freddy_2023', rep['overlapping_canonical_storms'])
            self.assertIn('structured_surge_mystery_case.nc', rep['unresolved_files'])

    def test_shortened_rollout_never_relabeled_as_24h(self):
        with tempfile.TemporaryDirectory() as tmpd:
            nc_path = Path(tmpd) / 'structured_surge_NA_test_20240101_short.nc'
            times = pd.date_range('2024-01-01', periods=11, freq='1h')  # max lead = +10h
            patch = DomainPatch('short_patch', 25.0, -80.0, span_deg=4.0, resolution=32)
            _write_synthetic_storm_nc(nc_path, times, patch)

            model = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3)
            res = run_paired_window_rollout(nc_path, model, torch.device('cpu'), requested_hrs=24, start_t=0, seed=42)
            leads = [r['lead_hr'] for r in res['lead_rows']]
            self.assertEqual(leads, list(range(1, 11)))
            self.assertNotIn(24, leads)
            self.assertTrue(all(r['is_shortened_rollout'] for r in res['lead_rows']))
            self.assertEqual(res['lead_rows'][-1]['actual_max_lead_hr'], 10)

            summary_rows, cohort_info = aggregate_storm_equal_summary(res['lead_rows'], primary_horizon=24, summary_horizons=(1, 6, 12, 24))
            self.assertEqual(summary_rows, [])
            self.assertEqual(cohort_info['primary_cohort_storms'], [])
            self.assertEqual(len(cohort_info['excluded_shortened_windows']), 1)

    def test_timestamp_alignment_and_gap_detection(self):
        t_good = pd.date_range('2024-05-01T00:00:00', periods=26, freq='1h').values
        audit_good = validate_hourly_timestamps(t_good, start_t=0, requested_hrs=24)
        self.assertEqual(audit_good['contiguous_valid_hrs'], 24)
        self.assertFalse(audit_good['has_timestamp_discontinuity'])
        self.assertEqual(audit_good['timestamps_utc'][-1], '2024-05-02T00:00:00Z')

        # Introduce a 2-hour jump after +3h
        t_gapped = np.concatenate([
            pd.date_range('2024-05-01T00:00:00', periods=4, freq='1h').values,
            pd.date_range('2024-05-01T05:00:00', periods=4, freq='1h').values,
        ])
        audit_gap = validate_hourly_timestamps(t_gapped, start_t=0, requested_hrs=6)
        self.assertTrue(audit_gap['has_timestamp_discontinuity'])
        self.assertEqual(audit_gap['discontinuity_step'], 4)
        self.assertEqual(audit_gap['contiguous_valid_hrs'], 3)

    def test_recurrent_state_reset_between_runs(self):
        torch.manual_seed(7)
        model = RecurrentSurgeUNet(in_channels=IN_CHANNELS, out_channels=3)
        model.eval()

        with tempfile.TemporaryDirectory() as tmpd:
            nc_path = Path(tmpd) / 'structured_surge_NA_reset_20240201_box.nc'
            times = pd.date_range('2024-02-01', periods=8, freq='1h')
            patch = DomainPatch('reset_box', 26.0, -82.0, span_deg=4.0, resolution=32)
            _write_synthetic_storm_nc(nc_path, times, patch)

            res1 = run_paired_window_rollout(nc_path, model, torch.device('cpu'), requested_hrs=4, start_t=0, seed=42)
            res2 = run_paired_window_rollout(nc_path, model, torch.device('cpu'), requested_hrs=4, start_t=0, seed=42)
            for r1, r2 in zip(res1['lead_rows'], res2['lead_rows']):
                self.assertAlmostEqual(r1['model_rmse_cm'], r2['model_rmse_cm'], places=6)

        # Verify non-zero ConvLSTM hidden state changes output vs reset (None)
        fseq = torch.randn(1, 2, 16, 32, 32)
        fluid = torch.zeros(1, 3, 32, 32)
        with torch.inference_mode():
            out_reset, _ = model(fseq, fluid, hidden_state=None, return_hidden=True)
            h_nonzero = (torch.ones(1, 256, 4, 4), torch.ones(1, 256, 4, 4))
            out_dirty, _ = model(fseq, fluid, hidden_state=h_nonzero, return_hidden=True)
        self.assertGreater(float(torch.max(torch.abs(out_reset - out_dirty)).item()), 1e-5)

    def test_strict_weight_compatibility_refusal(self):
        model19 = RecurrentSurgeUNet(in_channels=19, out_channels=3)
        model14 = RecurrentSurgeUNet(in_channels=14, out_channels=3)

        with tempfile.TemporaryDirectory() as tmpd:
            d = Path(tmpd)

            # 1. Refusal of 14ch -> 19ch partial/zero-padded weights under strict policy
            ckpt14 = d / 'legacy_14ch.pt'
            torch.save(model14.state_dict(), ckpt14)
            with self.assertRaises(CheckpointCompatibilityError):
                verify_and_load_model(model19, ckpt14, torch.device('cpu'), allow_adapted_14to19=False)

            # 2. Refusal of missing key
            sd_missing = model19.state_dict()
            sd_missing.pop('final_conv.bias')
            ckpt_missing = d / 'missing_key.pt'
            torch.save(sd_missing, ckpt_missing)
            with self.assertRaises(CheckpointCompatibilityError):
                verify_and_load_model(model19, ckpt_missing, torch.device('cpu'), allow_adapted_14to19=False)

            # 3. Refusal of unexpected key
            sd_unexp = model19.state_dict()
            sd_unexp['extra.weight'] = torch.zeros(1)
            ckpt_unexp = d / 'unexp_key.pt'
            torch.save(sd_unexp, ckpt_unexp)
            with self.assertRaises(CheckpointCompatibilityError):
                verify_and_load_model(model19, ckpt_unexp, torch.device('cpu'), allow_adapted_14to19=False)

            # 4. Refusal of non-finite weights
            sd_nan = model19.state_dict()
            sd_nan['final_conv.bias'] = torch.full_like(sd_nan['final_conv.bias'], float('nan'))
            ckpt_nan = d / 'nan_weight.pt'
            torch.save(sd_nan, ckpt_nan)
            with self.assertRaises(CheckpointCompatibilityError):
                verify_and_load_model(model19, ckpt_nan, torch.device('cpu'), allow_adapted_14to19=False)

    def test_causal_harmonic_baseline_skip_and_exact_recovery(self):
        times = pd.date_range('2023-01-12T00:00:00', periods=72, freq='1h').values
        res = 8
        ocean = np.ones((res, res), dtype=bool)
        ocean[:2, :] = False

        t_hr = np.arange(72, dtype=np.float64)
        # Exact 4-constituent tide (M2, S2, K1, O1) + mean
        sig_1d = (
            0.12
            + 0.70 * np.cos(2.0 * math.pi * t_hr / 12.4206012 + 0.4)
            + 0.25 * np.sin(2.0 * math.pi * t_hr / 12.0 + 1.1)
            + 0.18 * np.cos(2.0 * math.pi * t_hr / 23.9344696 - 0.3)
            + 0.10 * np.sin(2.0 * math.pi * t_hr / 25.8193417 + 0.8)
        )
        h_all = np.zeros((72, res, res), dtype=np.float32)
        h_all[:, ocean] = sig_1d[:, None].astype(np.float32)

        # 1. History < 36h (start_t=20 -> 20h elapsed) must be skipped
        res_short = fit_predict_causal_harmonic_tide(
            times_hist=times[:21],
            h_hist=h_all[:21],
            times_fut=times[21:45],
            ocean_mask=ocean,
            min_history_hrs=36.0,
        )
        self.assertEqual(res_short['status'], 'SKIPPED_INSUFFICIENT_HISTORY')
        self.assertIsNone(res_short['pred_h'])

        # 2. History >= 36h (start_t=40 -> 40h elapsed) recovers +24h tide accurately
        res_ok = fit_predict_causal_harmonic_tide(
            times_hist=times[:41],
            h_hist=h_all[:41],
            times_fut=times[41:65],
            ocean_mask=ocean,
            min_history_hrs=36.0,
        )
        self.assertEqual(res_ok['status'], 'OK')
        err_cm = np.abs(res_ok['pred_h'][:, ocean] - h_all[41:65, ocean]) * 100.0
        self.assertLess(float(np.sqrt(np.mean(err_cm ** 2))), 0.05)

    def test_canonical_3way_split_groups_aliases_and_rejects_unresolved(self):
        with tempfile.TemporaryDirectory() as tmpd:
            d = Path(tmpd)
            times = pd.date_range('2023-01-12', periods=4, freq='1h')
            patch_od = DomainPatch('odisha_ind', 20.0, 86.0, span_deg=4.0, resolution=16)
            patch_moz = DomainPatch('quelimane_moz', -18.0, 36.9, span_deg=4.0, resolution=16)
            patch_fl = DomainPatch('tampa_fl_usa', 27.6, -82.7, span_deg=4.0, resolution=16)

            f_leg = d / 'structured_surge_20230112.nc'
            f_ali = d / 'structured_surge_NI_tide_20230112_odisha.nc'
            f_fr1 = d / 'structured_surge_SI_freddy_20230224_vilankulo.nc'
            f_fr2 = d / 'structured_surge_SI_freddy_20230311_quelimane.nc'
            f_mil = d / 'structured_surge_NA_milton_20241009_tampa.nc'
            f_dan = d / 'structured_surge_NI_dana_20241024_odisha.nc'
            f_unk = d / 'structured_surge_unknown_x.nc'

            for fp, pt in ((f_leg, patch_od), (f_ali, patch_od), (f_fr1, patch_moz), (f_fr2, patch_moz), (f_mil, patch_fl), (f_dan, patch_od), (f_unk, patch_od)):
                _write_synthetic_storm_nc(fp, times, pt)

            with self.assertRaises(ValueError):
                split_by_canonical_storm_id([f_leg, f_unk], exclude_unresolved=True)

            tr, va, te, meta = split_by_canonical_storm_id([f_leg, f_ali, f_fr1, f_fr2, f_mil, f_dan], val_fraction=0.25, test_fraction=0.25)
            self.assertEqual(len(tr) + len(va) + len(te), 6)
            self.assertFalse(set(meta['train_ids']) & set(meta['val_ids']))
            self.assertFalse(set(meta['train_ids']) & set(meta['test_ids']))
            self.assertFalse(set(meta['val_ids']) & set(meta['test_ids']))
            # Verify Freddy_I and Freddy_II stayed in the exact same split
            in_tr = int(f_fr1 in tr) + int(f_fr2 in tr)
            in_va = int(f_fr1 in va) + int(f_fr2 in va)
            in_te = int(f_fr1 in te) + int(f_fr2 in te)
            self.assertEqual(max(in_tr, in_va, in_te), 2)

    def test_meteo_coordinate_realignment_on_shifted_patch(self):
        with tempfile.TemporaryDirectory() as tmpd:
            d = Path(tmpd)
            tag = 'test_shift'
            patch = DomainPatch('odisha_shifted', 19.95059, 86.00284, span_deg=3.898, resolution=32)
            # Build a linear spatial field wu(x, y) = 2*x + 3*y on [84..88, 18..22]
            src_y = np.linspace(18.0, 22.0, 32, dtype=np.float32)
            src_x = np.linspace(84.0, 88.0, 32, dtype=np.float32)
            sx, sy = np.meshgrid(src_x, src_y)
            wu = np.broadcast_to((2.0 * sx + 3.0 * sy)[None, :, :], (4, 32, 32)).copy()
            wv = np.zeros_like(wu)
            msl = np.full_like(wu, 100500.0)
            times = pd.date_range('2024-10-24', periods=4, freq='1h').values
            xr.Dataset(
                {'wind_u': (['time', 'y', 'x'], wu), 'wind_v': (['time', 'y', 'x'], wv), 'msl': (['time', 'y', 'x'], msl)},
                coords={'time': times, 'y': src_y, 'x': src_x},
            ).to_netcdf(d / f'meteo_{tag}.nc', engine='h5netcdf')

            with mock.patch.object(mesh_interpolator, 'PROCESSED_DIR', d):
                interp = mesh_interpolator.TensorInterpolator(resolution=32, allow_synthetic_topo=True)
                wu_out, _, msl_out, meta = interp._load_meteo_forcing_with_provenance(tag, patch, num_timesteps=4)

            self.assertTrue(meta['meteo_was_regridded'])
            self.assertTrue(meta['has_measured_msl'])
            gx, gy = patch.meshgrid()
            expected_wu = 2.0 * gx + 3.0 * gy
            np.testing.assert_allclose(wu_out[0], expected_wu, atol=1e-3)
            np.testing.assert_allclose(msl_out[0], 100500.0, atol=1e-1)

    def test_phase4_peak_metrics_and_ablation_configs(self):
        # Verify A/B/C/D config resolution
        c_a = resolve_experiment_config('A_data_no_rollout')
        c_b = resolve_experiment_config('B_pinn_no_rollout')
        c_c = resolve_experiment_config('C_data_pushforward')
        c_d = resolve_experiment_config('D_pinn_pushforward')
        self.assertEqual((c_a['pde_weight'], c_a['enable_pushforward']), (0.0, False))
        self.assertEqual((c_b['pde_weight'], c_b['enable_pushforward']), (1e-2, False))
        self.assertEqual((c_c['pde_weight'], c_c['enable_pushforward']), (0.0, True))
        self.assertEqual((c_d['pde_weight'], c_d['enable_pushforward']), (1e-2, True))

        # Verify strict cyclone data guard rejects calm-tide synthetic-fallback cubes
        with tempfile.TemporaryDirectory() as tmpd:
            fp = Path(tmpd) / 'structured_surge_20230112.nc'
            patch = DomainPatch('odisha_ind', 20.0, 86.0, span_deg=4.0, resolution=16)
            _write_synthetic_storm_nc(fp, pd.date_range('2023-01-12', periods=4, freq='1h'), patch)
            errs = validate_strict_cyclone_training_files([fp])
            self.assertGreater(len(errs), 0)

        # Verify peak elevation and timing error metrics
        valid = np.ones((4, 4), dtype=bool)
        ref = np.zeros((6, 4, 4), dtype=np.float32)
        ref[2] = 1.0  # peak at lead +3h (idx 2)
        pred = np.zeros((6, 4, 4), dtype=np.float32)
        pred[4] = 1.25  # peak at lead +5h (idx 4), +25 cm higher
        pers = np.zeros((6, 4, 4), dtype=np.float32)
        pk = compute_window_peak_metrics(pred, ref, pers, valid)
        self.assertAlmostEqual(pk['model_domain_peak_err_cm'], 25.0, places=4)
        self.assertEqual(pk['model_domain_peak_timing_err_hr'], 2)


if __name__ == '__main__':
    unittest.main()
