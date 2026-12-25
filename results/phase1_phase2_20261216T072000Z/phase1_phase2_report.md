# STORM-GRID Phase 1 Multi-Window Evaluation & Phase 2 Data-Integrity Audit

- **Generated (UTC):** `2026-12-16T07:40:40.017330+00:00`
- **Git Commit:** `3d6cc12d530fd555ff73dfcad25705569a9e8cbf` (`https://github.com/SrimannarayanP/STORM-GRID.git`)
- **Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` | Python `3.14.4` | PyTorch `2.14.1+cu130`
- **Checkpoint Evaluated:** `surge_unet_weights_epoch_10.pt` (SHA-256 `399bfbe71ab788510a5d9723f4fbc7a979ea3732f051737bfc1d9ae050da8138`, mode `adapted_14ch_to_19ch_2880_zero_padded`, `2,880` zero-padded weights on channels 3..7)
- **Subject Dataset:** `structured_surge_20230112.nc` — **`calm_tide_baseline`** (`NI_tide_20230112_odisha`), NOT a cyclone surge event. In-sample exploratory hindcast only.

## Phase 1 — Multi-Window Evaluation Across All 162 Eligible 24h Windows

- **Window Coverage:** `186` hourly steps (`2023-01-11T19:00Z` to `2023-01-19T12:00Z`) yield **`162` complete 24h windows** (`start_t = 0..161`), with `24` trailing indices (`162..185`) excluded as `<24h` shortened tails.
- **Causal Harmonic Baseline:** 4-constituent OLS (`M2, S2, K1, O1` + mean) fitted strictly on causal history `t <= start_t`. Origins `start_t = 0..35` (`36` windows) are skipped (`SKIPPED_INSUFFICIENT_HISTORY` because `<36h` history gives ill-conditioned $M_2/S_2$ design matrices with $\kappa > 50$); **`126` windows (`start_t = 36..161`, $\kappa \le 24.56$) are eligible**.

### 1.1 All-Window Model vs Persistence Summary (`N = 162` Windows, cm)

| Lead | Model RMSE Mean (Median / P95 / Worst) | Persist RMSE Mean (Median / P95 / Worst) | Model MAE Mean (Median / P95 / Worst) | Model Bias Mean | Nearshore <40m Model RMSE | PDE Residual Mean |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | 5.58 (5.10 / 9.31 / 13.17) | 15.80 (15.23 / 28.24 / 37.01) | 3.76 (3.50 / 7.13 / 10.28) | -0.03 | 10.63 | 0.0000 |
| +3h | 11.48 (10.92 / 19.48 / 25.02) | 43.05 (41.42 / 75.25 / 91.27) | 7.46 (7.06 / 13.60 / 18.30) | +0.04 | 22.74 | 0.0000 |
| +6h | 13.53 (12.27 / 23.46 / 27.86) | 62.71 (61.43 / 109.83 / 128.75) | 9.03 (7.93 / 16.73 / 21.18) | +0.10 | 26.05 | 0.0000 |
| +9h | 12.99 (12.09 / 20.97 / 24.41) | 49.82 (46.36 / 93.38 / 113.06) | 9.05 (8.59 / 15.42 / 19.58) | +0.20 | 23.40 | 0.0000 |
| +12h | 13.10 (12.23 / 19.61 / 26.07) | 20.86 (19.33 / 41.74 / 56.94) | 9.33 (9.11 / 13.73 / 19.46) | +0.32 | 22.71 | 0.0000 |
| +15h | 13.83 (13.07 / 21.99 / 24.32) | 38.88 (35.00 / 79.89 / 96.65) | 9.97 (9.32 / 15.62 / 18.60) | +0.43 | 24.08 | 0.0000 |
| +18h | 14.23 (13.26 / 22.94 / 25.98) | 61.30 (59.04 / 106.86 / 132.18) | 10.17 (9.34 / 17.91 / 21.72) | +0.52 | 24.49 | 0.0000 |
| +21h | 14.53 (13.69 / 21.40 / 24.27) | 52.90 (52.96 / 89.18 / 109.95) | 10.54 (9.97 / 16.84 / 18.52) | +0.70 | 24.46 | 0.0000 |
| +24h | 14.73 (13.71 / 23.52 / 27.59) | 16.74 (17.12 / 27.92 / 32.47) | 10.70 (10.24 / 15.77 / 20.21) | +0.86 | 24.77 | 0.0000 |

### 1.2 Paired 3-Way Comparison on Harmonic-Eligible Cohort (`N = 126` Windows, `start_t = 36..161`, cm)

| Lead | Model RMSE Mean (P95 / Worst) | Persist RMSE Mean (P95 / Worst) | Causal Harmonic RMSE Mean (P95 / Worst) | Model MAE Mean | Harmonic MAE Mean |
| :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | 4.93 (8.39 / 11.94) | 14.35 (24.77 / 29.10) | **2.68** (5.59 / 6.90) | 3.35 | 2.24 |
| +6h | 12.49 (21.33 / 25.77) | 58.51 (101.89 / 123.45) | **3.49** (6.74 / 8.11) | 8.48 | 3.01 |
| +12h | 12.53 (18.48 / 22.53) | 22.11 (46.97 / 56.94) | **3.87** (8.14 / 8.61) | 9.01 | 3.33 |
| +18h | 13.69 (21.67 / 25.67) | 56.79 (98.08 / 131.28) | **4.00** (8.23 / 8.90) | 9.89 | 3.44 |
| +24h | 13.97 (20.99 / 24.64) | 17.62 (28.07 / 32.47) | **4.70** (9.18 / 13.00) | 10.27 | 4.10 |

### 1.3 24h Window Peak Elevation & Peak Timing Error (`N = 162` Windows)
- **Model Domain-Max Peak Error (Mean / Median / P95):** `+13.83` / `+6.76` / `64.29 cm` (abs P95)
- **Model Pixel-Wise Temporal Peak MAE (Mean / Median):** `10.93` / `9.87 cm` (Persistence: `54.62 cm`; Causal Harmonic on N=126: `2.81 cm`)
- **Model Domain-Mean Peak Timing Error (Mean / Median Abs):** `-0.60` / `0.00 hr`
- **Storm-Surge Residual Error:** `UNAVAILABLE_NO_SEPARATE_ADCIRC_TIDE_FIELD` (raw `20230112` has only combined water level `zeta`, no `fields.htp.nc` / `fields.swl.nc`).

### 1.4 Drift vs Tidal Periodicity Decomposition (Measured Findings vs Hypotheses)

**Measured Findings:**
1. **Averaged across all 162 starting phases (`start_t = 0..161`),** the single-window `+6h`/`+24h` anomaly disappears: Persistence has massive semi-diurnal/diurnal phase error (`62.71 cm` at `+6h` and `61.30 cm` at `+18h`, dipping to `20.86 cm` at `+12h` and `16.74 cm` at `+24h`), whereas the adapted model achieves `5.58 cm` at `+1h`, `13.53 cm` at `+6h`, `13.10 cm` at `+12h`, and `14.73 cm` at `+24h` (`+0.452 cm/h` phase-averaged linear drift, $M_2$ periodic amplitude `1.51 cm`).
2. **Controlled Fixed-Target Evaluation (`t_target = 24..185`, `N = 162` identical target snapshots across all leads):** Isolating lead time with zero target-phase confounding reveals monotonic autoregressive degradation: Model mean RMSE grows from `5.14 cm` (`+1h`) to `14.73 cm` (`+24h`) with linear drift slope **`+0.466 cm/h`** ($M_2$ amplitude `1.45 cm`, $R^2 = 0.945$).
3. **Variance Explained ($\eta^2$):** Lead time explains **`19.8%`** of Model RMSE variance (vs `13.0%` by target tidal phase), whereas Persistence RMSE is dominated by phase change $\Delta\phi$ (`38.9%`).
4. **Causal Harmonic Baseline Outperforms Both on Pure Tide (`N = 126`):** On calm astronomical tides with >=36h history, causal 4-constituent harmonic OLS achieves `2.68 cm` (`+1h`) to `4.70 cm` (`+24h`), outperforming both the adapted neural model (`13.97 cm`) and persistence (`17.62 cm`).

**Hypotheses (Requiring Follow-Up Ablations, Not Yet Proven):**
- *Hypothesis 1:* Replacing the adapted `14ch->19ch` checkpoint (which has 2,880 zero-padded weights and was trained with legacy `40s` steps before the `300s` + `19ch` code refactor) with native 19ch training and pushforward curriculum should reduce the `+0.466 cm/h` fixed-target rollout drift.
- *Hypothesis 2:* The residual $M_2$-period oscillation (`1.45 cm`) in model error likely reflects shallow-shelf tidal amplitude bias coupled with the `5.6-11.2 km` wind-grid offset in `structured_surge_20230112.nc`, though wind stress on `20230112` is weak (`max 7.98 m/s`).

## Phase 2 — Data Integrity Audit & Bay of Bengal Pilot Feasibility

1. **Why Only 1 Simulation Existed Locally:** Legacy `batch_orchestrator.py` (commit `119cb8a`, `2026-10-17`) had no storm catalog and sliced `[:1]` from S3 (`20230112`). The 48-entry `GLOBAL_SEED_CATALOG` was added on `2026-12-12` (commit `93b368f`) and never executed afterward.
2. **Missing Atmospheric Pressure & Zero-Valued Ocean Velocities:** `wind_20230112.nc` (`2026-10-18`) queried GEE ERA5 for `u10, v10` only (omitting `pressure_msl`), so `mesh_interpolator.py` filled `msl = 101325.0 Pa` (`p_deficit = 0`). Legacy `batch_orchestrator.py` downloaded only `fields.cwl.nc` (omitting `fields.cwl.vel.nc`, `fields.htp.nc`, `fields.swl.nc`), leaving `u-vel = v-vel = 0.0` which `mesh_interpolator.py` replaced with synthetic Poisson+Ekman currents.
3. **Coordinate Alignment Bug Found & Fixed in `mesh_interpolator.py`:** In `structured_surge_20230112.nc`, `wind_20230112.nc` (`[84.0..88.0, 18.0..22.0]`) was pasted onto `structured_surge_20230112.nc` (`[84.05384..87.95184, 18.00159..21.89959]`) without spatial interpolation, causing **`dx = 0.05384 deg` (~5.63 km) and `dy = 0.10041 deg` (~11.17 km)** misalignment. `_load_meteo_forcing_with_provenance` now detects and bilinearly regrids any mismatch `> 1e-4 deg`.
4. **Datum & Forecast-Window Caveat:** `zeta` in `STOFS-2D-Global fields.cwl.nc` is **Combined Water Level (astronomical tide + surge) relative to model MSL**, over a `6h` nowcast + `180h` GFS forecast. For moving tropical cyclones, pairing day-3..7 GFS-driven ADCIRC forecasts with ERA5 reanalysis winds risks track mismatch; ingesting `fields.cwl.vel.nc`, `fields.htp.nc`, `fields.swl.nc` and constraining windows to nowcast/early forecast leads mitigates this.
5. **Bay of Bengal >=5 Cyclone Pilot Feasibility:** Curated **`8` Bay of Bengal landfalling cyclones** (2022–2024: Fengal, Dana, Remal, Michaung, Midhili, Hamoon, Mocha, Sitrang). Live S3/ERA5/ERDDAP probing inside this sandbox is **BLOCKED (`sandbox_network_egress_blocked = True`, HTTP 403 from sandbox egress proxy)**, and `s3://noaa-gestofs-pds/` only retains recent operational cycles (older 2022–2024 cycles require NOAA NCEI or pre-archived HF/local data). Run `verify_bob_pilot_sources.py` and `batch_orchestrator.py --basins NI` on an unrestricted host.

## Exact Reproducible Commands (Phases 1–4)

```bash
# 1. Run all unit tests (Phase 1-4 verification)
/home/sriman/cyclone-forecaster/venv/bin/python -m unittest discover -s /home/sriman/cyclone-forecaster/ai_engine/tests -v

# 2. Run Phase 1 (162 windows + causal harmonic) & Phase 2 audit
/home/sriman/cyclone-forecaster/venv/bin/python /home/sriman/cyclone-forecaster/ai_engine/eval_rollout.py --benchmark --all-windows --phase2-audit --split in-sample-exploratory --allow-adapted-14to19 --checkpoint /home/sriman/cyclone-forecaster/ai_engine/checkpoints/surge_unet_weights_epoch_10.pt --harmonic-min-history-hrs 36.0 --seed 42 --hours 24 --output-dir /home/sriman/cyclone-forecaster/results/phase1_phase2_20261216T072000Z

# 3. Host-only: verify live Bay of Bengal pilot endpoints & ingest >=5 cyclones
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/ingestion/verify_bob_pilot_sources.py --output /home/sriman/cyclone-forecaster/results/phase1_phase2_20261216T072000Z/bob_pilot_feasibility.json
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/ingestion/batch_orchestrator.py --basins NI --workers 2
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/ingestion/gee_ingestion.py
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/processing/mesh_interpolator.py

# 4. Phase 4 controlled 2x2 experiments (run ONLY after verified cyclone dataset is ready)
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/train.py --config-id A_data_no_rollout --epochs 15 --batch-size 2 --seed 42 --require-strict-cyclone-data
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/train.py --config-id B_pinn_no_rollout --epochs 15 --batch-size 2 --seed 42 --require-strict-cyclone-data
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/train.py --config-id C_data_pushforward --epochs 15 --batch-size 2 --seed 42 --require-strict-cyclone-data
/home/sriman/cyclone-forecaster/venv/bin/python ai_engine/train.py --config-id D_pinn_pushforward --epochs 15 --batch-size 2 --seed 42 --require-strict-cyclone-data
```
