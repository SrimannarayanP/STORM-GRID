# STORM-GRID Phase 3 & Phase 4 Report: Native 19-Channel Bay of Bengal Cyclone Training & Controlled 2x2 Ablation

- **Generated (UTC):** `2026-12-19T12:03:37.271410+00:00`
- **Git Revision:** `3d6cc12d530fd555ff73dfcad25705569a9e8cbf` (`https://github.com/SrimannarayanP/STORM-GRID.git`)
- **Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` | Python `3.14.4` | PyTorch `2.14.1+cu130`
- **Architecture:** Native 19-channel `RecurrentSurgeUNet(in_channels=19, out_channels=3, mode='direct')` (`7,093,315` parameters, `dt = 300s`, `12` sub-steps/hr)
- **Checkpoint Policy:** Strict native loading (`strict=True`, `0` missing/unexpected keys, `0` zero-padded weights); legacy 14-channel checkpoints (`surge_unet_weights_epoch_1..10.pt`) preserved untouched.
- **Canonical Storm Split (`train / val / test`):** Train `['NI_fengal_2024', 'NI_hamoon_2023', 'NI_michaung_2023']` | Val `['NI_midhili_2023']` | Independent Test `['NI_mocha_2023']` (`has_storm_leakage = False`).

## 1. Phase 2->3 Dataset Summary (Pre-Landfall 73h STOFS-2D-Global + Same-Cycle 0.25 deg GFS)

| Storm (`event_id`) | Cycle UTC | Patch (`span_deg`) | Ocean / Shelf <40m Cells | Min MSL (hPa) | Max Wind (m/s) | Peak SWL t36..72 (m) | CWL-HTP-SWL Diff (cm) | Split |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NI_fengal_20241130_puducherry` | `2024-11-28T12:00:00Z` | `puducherry_tn_ind` (4.0°) | 33438 / 3956 | 992.7 | 22.19 | 0.276 | 0.0000 | `train` |
| `NI_hamoon_20231024_chittagong` | `2023-10-22T12:00:00Z` | `chittagong_coxs_bgd` (4.0°) | 26325 / 13851 | 1001.4 | 17.61 | 0.383 | 0.0000 | `train` |
| `NI_michaung_20231204_andhra` | `2023-12-03T00:00:00Z` | `nellore_ap_ind` (4.0°) | 25480 / 3763 | 988.8 | 25.36 | 0.563 | 0.0000 | `train` |
| `NI_midhili_20231117_barisal` | `2023-11-15T00:00:00Z` | `barisal_meghna_bgd` (4.0°) | 36012 / 16614 | 1004.5 | 19.85 | 0.363 | 0.0000 | `val` |
| `NI_mocha_20230514_rakhine` | `2023-05-12T00:00:00Z` | `sittwe_rakhine_mmr` (4.0°) | 36169 / 11797 | 939.7 | 54.54 | 2.551 | 0.0000 | `test` |

All cubes use true ADCIRC velocities (`velocity_is_synthetic_fallback = 0`), varying same-cycle GFS pressure (`msl_is_fallback_constant = 0`), causal per-hour wet-node linear interpolation, native ADCIRC depth (`topo_is_synthetic = 0`), and operational companion tidal (`tide_htp`) and storm-surge residual (`surge_residual_h`) references.

## 2. Phase 3 Training Provenance (`seed = 42`, `--no-warm-start`, `15` epochs, `batch_size = 2`)

| Arm | Config | PDE Weight | Pushforward | Best Val 12h Loss | Strict Native SHA-256 (first 16) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `A_data_no_rollout` | A (Data, k=0) | `0.0` | `False` | 0.000394 | `64ad294117a99c15...` (7,093,315 params, 0 zero-padded) |
| `B_pinn_no_rollout` | B (PINN, k=0) | `0.01` | `False` | 0.000389 | `93e33535c2f817f2...` (7,093,315 params, 0 zero-padded) |
| `C_data_pushforward` | C (Data, Pushforward) | `0.0` | `True` | 0.001063 | `34e6492521226848...` (7,093,315 params, 0 zero-padded) |
| `D_pinn_pushforward` | D (PINN, Pushforward) | `0.01` | `True` | 0.001322 | `34341481bddf9868...` (7,093,315 params, 0 zero-padded) |

## 3. Horizon Error Metrics (+1, +6, +12, +24h) — Held-Out Validation Split (Used for Best-Epoch Selection)

| Lead | Arm | CWL RMSE Mean (Med / P95 / Worst) cm | MAE cm | Bias cm | Persist RMSE cm | Harmonic RMSE cm | Surge-Res RMSE cm |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | `A_data_no_rollout` | 31.93 (33.34 / 42.24 / 42.43) | 29.30 | -0.76 | 34.42 | 7.66 | 31.93 |
| +1h | `B_pinn_no_rollout` | 32.09 (33.84 / 42.18 / 42.72) | 29.46 | -0.15 | 34.42 | 7.66 | 32.09 |
| +1h | `C_data_pushforward` | 29.45 (30.77 / 38.88 / 39.20) | 27.07 | -0.92 | 34.42 | 7.66 | 29.45 |
| +1h | `D_pinn_pushforward` | 31.43 (31.66 / 42.78 / 44.42) | 28.80 | -3.21 | 34.42 | 7.66 | 31.43 |
| +6h | `A_data_no_rollout` | 124.09 (122.38 / 160.29 / 167.51) | 112.97 | -4.63 | 126.86 | 10.44 | 124.09 |
| +6h | `B_pinn_no_rollout` | 124.64 (119.86 / 164.04 / 171.08) | 113.48 | -1.49 | 126.86 | 10.44 | 124.64 |
| +6h | `C_data_pushforward` | 109.08 (109.58 / 141.00 / 143.40) | 98.85 | -8.38 | 126.86 | 10.44 | 109.08 |
| +6h | `D_pinn_pushforward` | 113.97 (116.80 / 151.20 / 157.31) | 103.11 | -11.19 | 126.86 | 10.44 | 113.97 |
| +12h | `A_data_no_rollout` | 20.29 (18.19 / 32.51 / 33.21) | 16.68 | +3.10 | 31.70 | 10.34 | 20.29 |
| +12h | `B_pinn_no_rollout` | 22.85 (20.43 / 36.75 / 37.60) | 19.56 | +5.25 | 31.70 | 10.34 | 22.85 |
| +12h | `C_data_pushforward` | 33.22 (35.01 / 46.17 / 46.56) | 27.45 | -11.24 | 31.70 | 10.34 | 33.22 |
| +12h | `D_pinn_pushforward` | 19.08 (19.16 / 29.36 / 32.06) | 14.47 | +1.27 | 31.70 | 10.34 | 19.08 |
| +24h | `A_data_no_rollout` | 24.14 (20.90 / 36.21 / 37.66) | 21.32 | +7.84 | 24.45 | 9.86 | 24.14 |
| +24h | `B_pinn_no_rollout` | 25.19 (22.69 / 36.24 / 37.85) | 22.10 | +5.54 | 24.45 | 9.86 | 25.19 |
| +24h | `C_data_pushforward` | 43.76 (47.54 / 51.94 / 52.55) | 36.60 | -11.73 | 24.45 | 9.86 | 43.76 |
| +24h | `D_pinn_pushforward` | 41.35 (43.35 / 61.81 / 62.35) | 35.65 | -32.53 | 24.45 | 9.86 | 41.35 |

## 3. Horizon Error Metrics (+1, +6, +12, +24h) — Independent Test Split (Completely Untouched During Training & Model Selection)

| Lead | Arm | CWL RMSE Mean (Med / P95 / Worst) cm | MAE cm | Bias cm | Persist RMSE cm | Harmonic RMSE cm | Surge-Res RMSE cm |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | `A_data_no_rollout` | 12.26 (13.44 / 17.28 / 17.48) | 11.61 | -0.15 | 16.34 | 7.98 | 12.26 |
| +1h | `B_pinn_no_rollout` | 12.05 (13.13 / 17.81 / 18.07) | 11.45 | -1.21 | 16.34 | 7.98 | 12.05 |
| +1h | `C_data_pushforward` | 15.34 (15.68 / 23.59 / 23.86) | 14.39 | -0.55 | 16.34 | 7.98 | 15.34 |
| +1h | `D_pinn_pushforward` | 11.30 (10.58 / 18.22 / 18.83) | 10.37 | -0.38 | 16.34 | 7.98 | 11.30 |
| +6h | `A_data_no_rollout` | 47.12 (48.81 / 70.93 / 72.23) | 42.69 | -4.97 | 60.58 | 21.29 | 47.12 |
| +6h | `B_pinn_no_rollout` | 46.97 (45.39 / 75.14 / 75.60) | 42.39 | -11.01 | 60.58 | 21.29 | 46.97 |
| +6h | `C_data_pushforward` | 51.35 (51.34 / 73.63 / 78.10) | 47.34 | -4.38 | 60.58 | 21.29 | 51.35 |
| +6h | `D_pinn_pushforward` | 45.02 (45.72 / 63.02 / 66.69) | 40.75 | -3.50 | 60.58 | 21.29 | 45.02 |
| +12h | `A_data_no_rollout` | 23.56 (23.08 / 26.60 / 28.96) | 19.50 | -10.47 | 31.32 | 21.43 | 23.56 |
| +12h | `B_pinn_no_rollout` | 29.77 (29.53 / 34.11 / 34.28) | 25.03 | -20.94 | 31.32 | 21.43 | 29.77 |
| +12h | `C_data_pushforward` | 31.45 (25.16 / 59.71 / 60.83) | 27.48 | -17.31 | 31.32 | 21.43 | 31.45 |
| +12h | `D_pinn_pushforward` | 44.06 (27.89 / 95.85 / 100.10) | 39.26 | -29.06 | 31.32 | 21.43 | 44.06 |
| +24h | `A_data_no_rollout` | 58.57 (55.06 / 82.96 / 85.39) | 47.29 | +26.64 | 37.33 | 24.67 | 58.57 |
| +24h | `B_pinn_no_rollout` | 55.39 (52.67 / 71.54 / 74.57) | 44.30 | +13.42 | 37.33 | 24.67 | 55.39 |
| +24h | `C_data_pushforward` | 47.96 (42.13 / 72.88 / 73.81) | 41.44 | -24.04 | 37.33 | 24.67 | 47.96 |
| +24h | `D_pinn_pushforward` | 79.84 (77.14 / 118.45 / 122.53) | 72.69 | -64.89 | 37.33 | 24.67 | 79.84 |

## 4. Pooled (+1..+24h) Nearshore (<40m / <10m) & Storm-Surge Residual Error (cm)

| Split | Method | All-Ocean CWL RMSE | Nearshore <40m RMSE | Nearshore <10m RMSE | Surge-Residual (SWL) RMSE | Surge-Residual Bias | Nearshore <40m SWL RMSE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `val` | `A_data_no_rollout` | 81.02 | 90.33 | 89.74 | 81.02 | +0.41 | 90.33 |
| `val` | `B_pinn_no_rollout` | 81.39 | 90.27 | 89.52 | 81.39 | +1.10 | 90.27 |
| `val` | `C_data_pushforward` | 70.80 | 81.49 | 81.79 | 70.80 | -11.85 | 81.49 |
| `val` | `D_pinn_pushforward` | 75.65 | 85.17 | 84.58 | 75.65 | -10.31 | 85.17 |
| `val` | `Persistence` | 87.90 | 94.76 | 92.06 | 87.90 | — | — |
| `val` | `Harmonic` | 10.31 | 14.10 | 15.02 | 10.31 | — | 14.10 |
| `test` | `A_data_no_rollout` | 46.38 | 49.35 | 51.53 | 46.38 | +0.20 | 49.35 |
| `test` | `B_pinn_no_rollout` | 47.93 | 49.91 | 51.65 | 47.93 | -8.65 | 49.91 |
| `test` | `C_data_pushforward` | 44.75 | 48.66 | 49.77 | 44.75 | -15.12 | 48.66 |
| `test` | `D_pinn_pushforward` | 55.81 | 53.45 | 54.34 | 55.81 | -32.63 | 53.45 |
| `test` | `Persistence` | 53.26 | 59.66 | 61.94 | 53.26 | — | — |
| `test` | `Harmonic` | 22.34 | 23.27 | 25.76 | 22.34 | — | 23.27 |

## 5. Peak Elevation Error (cm) & Peak Timing Error (hours)

| Split | Arm | Model Pixel Peak MAE cm | Harmonic Pixel Peak MAE cm | Model Pixel Timing MAE hr | Harmonic Timing MAE hr | Nearshore <40m Peak MAE cm (Model / Harm) | Nearshore <40m Timing MAE hr (Model / Harm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `val` | `A_data_no_rollout` | 83.79 | 6.64 | 4.72 | 0.38 | 97.49 / 9.13 | 6.67 / 0.70 |
| `val` | `B_pinn_no_rollout` | 85.21 | 6.64 | 5.66 | 0.38 | 99.09 / 9.13 | 8.34 / 0.70 |
| `val` | `C_data_pushforward` | 77.81 | 6.64 | 7.37 | 0.38 | 91.62 / 9.13 | 10.00 / 0.70 |
| `val` | `D_pinn_pushforward` | 91.70 | 6.64 | 7.68 | 0.38 | 103.40 / 9.13 | 9.51 / 0.70 |
| `test` | `A_data_no_rollout` | 44.15 | 23.64 | 2.93 | 1.51 | 48.08 / 24.70 | 2.35 / 1.40 |
| `test` | `B_pinn_no_rollout` | 51.99 | 23.64 | 2.87 | 1.51 | 53.97 / 24.70 | 2.27 / 1.40 |
| `test` | `C_data_pushforward` | 56.69 | 23.64 | 7.69 | 1.51 | 67.57 / 24.70 | 6.97 / 1.40 |
| `test` | `D_pinn_pushforward` | 59.03 | 23.64 | 11.42 | 1.51 | 57.56 / 24.70 | 11.56 / 1.40 |

## 6. Decomposed Shallow-Water Physical Equation Residuals

| Split | Arm | Total PDE Loss | Mass MSE | Momentum-X MSE | Momentum-Y MSE | Smoothness MSE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `val` | `A_data_no_rollout` | 2.8602e-07 | 2.0694e-10 | 4.1250e-10 | 2.5761e-10 | 2.8515e-05 |
| `val` | `B_pinn_no_rollout` | 2.8586e-07 | 1.9828e-10 | 4.0600e-10 | 2.5370e-10 | 2.8500e-05 |
| `val` | `C_data_pushforward` | 2.8754e-07 | 3.2113e-10 | 2.7883e-10 | 1.7125e-10 | 2.8677e-05 |
| `val` | `D_pinn_pushforward` | 2.8965e-07 | 5.9387e-10 | 3.7686e-10 | 2.1594e-10 | 2.8846e-05 |
| `test` | `A_data_no_rollout` | 8.2137e-08 | 2.9236e-10 | 1.0230e-10 | 7.2771e-11 | 8.1670e-06 |
| `test` | `B_pinn_no_rollout` | 8.1477e-08 | 2.5946e-10 | 8.7792e-11 | 6.2873e-11 | 8.1067e-06 |
| `test` | `C_data_pushforward` | 8.2388e-08 | 3.7453e-10 | 7.0764e-11 | 5.5974e-11 | 8.1887e-06 |
| `test` | `D_pinn_pushforward` | 8.2246e-08 | 2.0772e-10 | 6.8938e-11 | 4.8473e-11 | 8.1921e-06 |

## 7. Initial-State Elevation Perturbation Sensitivity (Test Storm `NI_mocha_20230514_rakhine`, `start_t = 40`, 5 seeds)

| Arm | Noise SD | +1h Delta RMSE (cm) | +6h Delta RMSE (cm) | +12h Delta RMSE (cm) | +24h Delta RMSE (cm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A_data_no_rollout` | 5 cm | +1.08 ± 0.03 | +0.09 ± 0.03 | +0.44 ± 0.02 | +0.38 ± 0.02 |
| `A_data_no_rollout` | 10 cm | +3.85 ± 0.06 | +0.48 ± 0.05 | +1.83 ± 0.04 | +1.31 ± 0.05 |
| `B_pinn_no_rollout` | 5 cm | +1.12 ± 0.03 | +0.08 ± 0.03 | +0.25 ± 0.03 | +0.31 ± 0.03 |
| `B_pinn_no_rollout` | 10 cm | +3.96 ± 0.06 | +0.44 ± 0.06 | +1.20 ± 0.06 | +1.16 ± 0.05 |
| `C_data_pushforward` | 5 cm | +0.75 ± 0.03 | +0.00 ± 0.02 | +0.59 ± 0.01 | +0.34 ± 0.01 |
| `C_data_pushforward` | 10 cm | +2.84 ± 0.06 | +0.26 ± 0.05 | +2.15 ± 0.04 | +1.29 ± 0.03 |
| `D_pinn_pushforward` | 5 cm | +1.13 ± 0.02 | +0.10 ± 0.02 | +0.42 ± 0.01 | -0.08 ± 0.03 |
| `D_pinn_pushforward` | 10 cm | +3.98 ± 0.06 | +0.57 ± 0.05 | +1.70 ± 0.02 | -0.01 ± 0.05 |

## 8. GPU Memory & 24h Rollout Inference Latency (`batch_size = 1`, 288 sub-steps)

| Arm | Timed Repeats | Median (s) | p95 (s) | Mean ± SD (s) | Peak Allocated VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A_data_no_rollout` | 5 (+3 warmup) | 3.2493 | 3.2622 | 3.2432 ± 0.0182 | 1340.33 |
| `B_pinn_no_rollout` | 5 (+3 warmup) | 3.2083 | 3.2491 | 3.2218 ± 0.0226 | 1340.40 |
| `C_data_pushforward` | 5 (+3 warmup) | 3.2219 | 3.2393 | 3.2267 ± 0.0102 | 1340.33 |
| `D_pinn_pushforward` | 20 (+3 warmup) | 3.2532 | 3.3215 | 3.2646 ± 0.0294 | 1340.40 |

## 9. Limitations & Methodological Caveats

1. **Small Canonical Storm Sample Size:** 5 operational BoB cyclones yield small held-out splits (`3` train / `1` val / `1` independent test storm). Per-window statistics (`13` complete 24h windows/storm) reflect intra-storm evolution rather than independent storm degrees of freedom.
2. **Validation vs Out-of-Distribution Cat-5 Test Regime:** Validation `['NI_midhili_2023']` (`min_msl=1004.55 hPa`, `peak_swl(t36..72)=0.363 m`) tests in-distribution cyclone intensity on an unseen macro-tidal estuary, whereas independent test `['NI_mocha_2023']` (`min_msl=939.7 hPa`, `max_wind=54.54 m/s`, `peak_swl(t36..72)=2.551 m`) is an out-of-distribution Category-5 stress test (~`4.5x` larger non-tidal surge residual than the training set max `0.563 m`).
3. **Model-World Reference Targets:** Evaluation compares the neural surrogate against operational NOAA `STOFS-2D-Global` ADCIRC fields driven by `GFS 0.25°` atmospheric forcing (operational forecast trajectories), not sparse tide-gauge observations.
4. **Regional Domain Scope:** Training and testing cover coastal Bay of Bengal (`NI` basin) patches only; cross-basin and Southern Hemisphere generalization are untested in this Phase 3/4 pilot.

## 10. ETH Fellowship Claim Ledger

| Proposed Claim | Measured Result | Evidence File | Cohort / Denominator | Split | Caveat |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Native 19ch 2x2 trained cleanly with zero fallbacks | 5 strict cyclone cubes, all `19ch` native (`7,093,315` params) | `dataset_manifest.json`, `phase3_phase4_manifest.json` | 5 BoB storms / 75 train & 25 val windows (`12h`) | `train/val/test` | STOFS-2D-Global + GFS 0.25° operational model world |
| Best +24h independent test CWL RMSE vs Persistence/Harmonic | `C_data_pushforward`: `47.96 cm` vs Persist `37.33 cm` & Harm `24.67 cm` | `horizon_metrics_by_split.csv` | 1 canonical test storm / 13 windows (`+24h`) | `test` | Small storm count (`N_test = 1`), OOD Cat-5 intensity |
| Arm D (`D_pinn_pushforward`) +24h val & test performance | Val RMSE `41.35 cm` (SWL `41.35 cm`); Test RMSE `79.84 cm` (SWL `79.84 cm`) | `horizon_metrics_by_split.csv`, `nearshore_and_surge_residual_summary.csv` | `N_val=1` (13 wins), `N_test=1` (13 wins) | `val/test` | Identical seed/budget 2x2 comparison across all 4 arms |
| Negative / mixed baseline & ablation findings (reported verbatim) | Val +24h: best neural `A_data_no_rollout` (`24.14 cm`) vs Causal Harmonic (`9.86 cm`); Test OOD +24h: best neural `C_data_pushforward` (`47.96 cm`), `D_pinn_pushforward` (`79.84 cm`) vs Causal Harmonic (`24.67 cm`) | `horizon_metrics_by_split.csv`, `nearshore_and_surge_residual_summary.csv` | All 4 matched arms vs Causal Harmonic & Persistence | `val/test` | Pure harmonic beats neural where tide dominates or OOD wind/pressure exceeds training max |
| 24h autoregressive GPU runtime & memory footprint | Median `3.2532 s`, p95 `3.3215 s`, `1340.40 MiB` | `runtime_gpu_benchmark.csv` | 20 CUDA-sync repeats (`288` substeps, `batch_size=1`) | `test` | Excludes file I/O and plotting; RTX 4050 Laptop GPU |

## 11. Exact Reproduction Commands

```bash
export MPLCONFIGDIR=/tmp/stormplot PYTHONDONTWRITEBYTECODE=1
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/ingestion/bob_cyclone_ingest.py build-grids --raw-dir ai_engine/data/bob_cyclone_raw --out-dir ai_engine/data/bob_cyclone_tensors
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/phase3_phase4_runner.py --tensor-dir ai_engine/data/bob_cyclone_tensors --ckpt-root ai_engine/checkpoints/phase3_phase4_20261219T093000Z
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/phase3_phase4_eval.py --ckpt-root ai_engine/checkpoints/phase3_phase4_20261219T093000Z --tensor-dir ai_engine/data/bob_cyclone_tensors --output-dir results/phase3_phase4_20261219T093000Z
/home/sriman/cyclone-forecaster/venv/bin/python -m unittest discover -s ai_engine/tests -v
sha256sum --check --quiet results/continuation_20261216T0943Z/SHA256SUMS
```
