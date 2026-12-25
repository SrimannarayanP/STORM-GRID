# Cyclone Forecaster & STORM-GRID Evaluation Report

- **Generated (UTC):** `2026-12-16T06:53:53.523198+00:00`
- **Git Commit (`STORM-GRID`):** `3d6cc12d530fd555ff73dfcad25705569a9e8cbf` (`origin = https://github.com/SrimannarayanP/STORM-GRID.git`)
- **Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6140.5 MiB VRAM), Python `3.14.4`, PyTorch `2.14.1+cu130`
- **Evaluation Split Mode:** `in-sample-exploratory`

## 1. Two-Repository Resolution (PRD §1)

- **Repo 1 (`https://github.com/SrimannarayanP/cyclone-forecaster`, Puri parametric impact pipeline):** **BLOCKED (`MISSING_REPO_CHECKOUT`)**. Not cloned or mounted under `/home/sriman` or `/tmp` (`backend/main.py` and `backend/algorithms/surge_inundation.py` absent locally; `frontend/` is empty). Although local terrain GeoTIFFs exist (`srtm_puri.tif`, `bathymetry_bay_of_bengal.tif`, `puri_unified_mesh.tif`), the parametric backend was not executed or rebuilt.
- **Non-comparability Rule:** Hazard inundation polygons (cyclone-forecaster backend) and 2D sea-surface elevation grids (STORM-GRID) measure different physical quantities and must never be compared via RMSE or speedup claims.
- **Repo 2 (`STORM-GRID`, learned surrogate):** Mounted in `/home/sriman/cyclone-forecaster/ai_engine/`. Zero scientific model files or checkpoints were modified.

## 2. P0 Audit Summary (PRD §2)

- **Primary Checkpoint:** `surge_unet_weights_epoch_10.pt` | SHA-256: `399bfbe71ab788510a5d9723f4fbc7a979ea3732f051737bfc1d9ae050da8138` | Epoch: `10` (from 10 consecutive hourly-epoch checkpoints saved `2026-11-03 14:22Z..14:49Z`; **0 training log files found on disk**).
- **Weight Compatibility:** Checkpoint has `7,090,435` float32 parameters with 14-channel input conv `(64, 14, 3, 3)`. Current `RecurrentSurgeUNet(in_channels=19)` has `7,093,315` parameters. Strict key names match (`0` missing, `0` unexpected), but `down1.conv.0.weight` mismatches `(64, 14, 3, 3)` vs `(64, 19, 3, 3)`. Under `--split val` strict mode, loading is **refused**. Under explicit `--allow-adapted-14to19`, `load_checkpoint_flexible` rotates 8 tidal channels via SO(2) around `86.0E` and **zero-pads `2,880` weights** (`down1.conv.0.weight[:, 3:8]`) for `p_deficit, sin_lat, cos_lat, sin_lon, cos_lon` (`weight_mode = adapted_14ch_to_19ch_2880_zero_padded`).
- **Baseline B (data-only neural checkpoint) & Ablation Checkpoints:** **UNAVAILABLE** locally (no data-only or non-pushforward checkpoints exist).
- **Target Provenance & Datum:** `structured_surge_20230112.nc` (SHA-256 `fac180da74239e9d3167abb7e6ee497c28a52258ab8e2918aae60f6e559db15b`) interpolates `zeta` from NOAA `GESTOFS / STOFS-2D-Global` operational ADCIRC (`unstructured_surge_20230112.nc`, `1,714` nodes, `186` hourly steps `2023-01-11T19:00Z` to `2023-01-19T12:00Z`). Values represent **simulated combined total water elevation (tide + meteorological residual) relative to model MSL**, not pure surge residual and not tide-gauge observations. Catalogued as `CalmTide_Legacy` (`NI_tide_20230112_odisha`, max 10m wind `7.98 m/s` from ERA5 hindcast, uniform fallback `msl = 101325 Pa`); `surge_u, surge_v` are synthesized fallback currents from `mesh_interpolator.py` (raw ADCIRC `u-vel/v-vel` were `0.0`).
- **Split & Leakage Audit:** Stratified split over available structured tensors (`N = 1` file) yields **`train = 1` (`162` 24h windows), `val = 0`, `test = 0`**. Strict held-out validation is therefore **BLOCKED (`BLOCKED_NO_VALIDATION_STORMS`)**; `20230112` is never re-split into a fake test set. Any rollout on `20230112` is labeled **`in_sample_exploratory` (calm-tide hindcast)**.

## 3. P0 Paired Forecast Results vs Persistence (cm, `in_sample_exploratory`, N=1 Storm)

| Lead (h) | Cohort | Storms / Windows | Valid Ocean Cells (Excluded) | Model RMSE (cm) | Persist RMSE (cm) | Rel RMSE Red (%) | Model MAE (cm) | Persist MAE (cm) | Model Bias (cm) | Persist Bias (cm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | fixed_complete_0_to_24h | 1 / 1 | 34538 (0) | 6.66 | 25.22 | +73.60% | 4.17 | 24.64 | -3.94 | +24.59 |
| +6h | fixed_complete_0_to_24h | 1 / 1 | 34288 (250) | 22.60 | 115.80 | +80.48% | 14.96 | 110.47 | +9.17 | +110.47 |
| +12h | fixed_complete_0_to_24h | 1 / 1 | 34538 (0) | 17.46 | 19.37 | +9.85% | 11.35 | 19.04 | +1.79 | +19.04 |
| +24h | fixed_complete_0_to_24h | 1 / 1 | 34538 (0) | 27.59 | 6.29 | -338.78% | 20.21 | 5.94 | -4.48 | -4.97 |
| +48h | complete_extended_48h | 1 / 1 | 34538 (0) | 22.63 | 9.54 | -137.09% | 17.09 | 6.73 | -6.25 | -2.45 |
| +72h | complete_extended_72h | 1 / 1 | 34538 (0) | 23.45 | 17.10 | -37.16% | 17.40 | 8.50 | -8.33 | +8.03 |

- **Key Interpretation (Positive & Negative Results):** At `+1h` and `+6h` (quarter/half semi-diurnal tidal reversal), the adapted surrogate reduces RMSE vs persistence (`6.66` vs `25.22 cm` at `+1h`; `22.60` vs `115.80 cm` at `+6h`). However, at `+24h` (and similarly at `+48h`/`+72h`), persistence beats the autoregressive rollout (`6.29` vs `27.59 cm`, `-338.78%` relative reduction) because `20230112` is a calm-tide periodic signal whose semi-diurnal/diurnal phase nearly repeats every ~24 hours while multi-hour autoregressive rollout accumulates drift.
- **Observed Spatial Limitation (`figures/paired_24h_best_worst_cohort.png`):** On the `+24h` error map, reference GESTOFS `zeta` rises northeastward toward the northern Bay of Bengal / Dhamra-Balasore shelf (`20.8-21.8N, 86.8-87.9E`), whereas the rollout underpredicts the northeastern shelf (negative blue error band) and overpredicts along the southwestern Puri-Gopalpur coast (`18.2-20.0N, 84.1-86.4E`, positive red error band). With `N = 1`, we report this observed spatial gradient error without making causal claims about its origin.

## 4. P0 Runtime and Peak GPU Memory (Batch Size = 1, 24h = 288 Sub-Steps)

- **Device / Dtype / Shape:** `NVIDIA GeForce RTX 4050 Laptop GPU` | `torch.float32` | `(1, 19, 256, 256) x 288 sub-steps`
- **Protocol:** `3` warmups + `20` timed repeats (CUDA synchronized before/after; I/O, plotting, and network excluded)
- **Latency:** Median **`3.5675 s`** | p95 **`3.7074 s`** | Mean `3.5787 s` ± `0.0694 s`
- **Peak Allocated GPU Memory:** **`1341.15 MiB`**

## 5. P1 Extensions: Initial-State Perturbation Sensitivity, Ablation Plan & Bootstrap

- **Controlled Initial-State Elevation Sensitivity (5 seeds per level, fixed velocities/forcing/weights; NOT sensor assimilation / DiffDA):**

| Noise SD | Lead (h) | Exact RMSE (cm) | Perturbed Mean +/- SD (cm) | Paired Delta RMSE Mean +/- SD (cm) |
| :---: | :---: | :---: | :---: | :---: |
| 5 cm | +1h | 6.66 | 8.32 +/- 0.04 | +1.66 +/- 0.04 |
| 5 cm | +6h | 22.60 | 23.01 +/- 0.01 | +0.41 +/- 0.01 |
| 5 cm | +12h | 17.46 | 18.16 +/- 0.01 | +0.70 +/- 0.01 |
| 5 cm | +24h | 27.59 | 28.13 +/- 0.01 | +0.54 +/- 0.01 |
| 10 cm | +1h | 6.66 | 11.97 +/- 0.08 | +5.32 +/- 0.08 |
| 10 cm | +6h | 22.60 | 24.38 +/- 0.01 | +1.78 +/- 0.01 |
| 10 cm | +12h | 17.46 | 20.00 +/- 0.03 | +2.54 +/- 0.03 |
| 10 cm | +24h | 27.59 | 29.46 +/- 0.02 | +1.87 +/- 0.02 |

- **Storm Bootstrap Uncertainty:** **UNAVAILABLE (`N = 1` storm < 2)** — multi-storm bootstrapping requires pulling >= 2 distinct storms.
- **Future Matched 2x2 Ablation Training Plan (Physics Loss x Pushforward Curriculum):**
  Run 4 matched 15-epoch trainings on the identical stratified multi-basin split (`seed=42`, `batch_size=2`, `AdamW lr=2e-4`, `CosineAnnealingLR eta_min=2e-5`, `max_rollout_hrs=12`, `sub_steps=12`) varying only `(pde_weight in {0.0, 1e-2}) x (pushforward_k_schedule in {0, min(11, 2*epoch)})` from identical initialization.

## 6. Reproducible Commands & Resume Blockers

```bash
# Unit tests (all synthetic fixtures isolated in TemporaryDirectory)
/home/sriman/cyclone-forecaster/venv/bin/python -m unittest discover -s /home/sriman/cyclone-forecaster/ai_engine/tests -v

# Primary strict held-out validation audit (verifies strict refusal + 0-val blocker)
/home/sriman/cyclone-forecaster/venv/bin/python /home/sriman/cyclone-forecaster/ai_engine/eval_rollout.py --benchmark --split val --checkpoint /home/sriman/cyclone-forecaster/ai_engine/checkpoints/surge_unet_weights_epoch_10.pt --start-t 0 --seed 42 --hours 24 --output-dir /home/sriman/cyclone-forecaster/results/eval_20261216T064500Z/val_strict_audit

# Exploratory in-sample + runtime + P1 sensitivity benchmark
/home/sriman/cyclone-forecaster/venv/bin/python /home/sriman/cyclone-forecaster/ai_engine/eval_rollout.py --benchmark --split in-sample-exploratory --allow-adapted-14to19 --checkpoint /home/sriman/cyclone-forecaster/ai_engine/checkpoints/surge_unet_weights_epoch_10.pt --start-t 0 --seed 42 --hours 24 --extended-horizons 48 72 --run-runtime --run-sensitivity --output-dir /home/sriman/cyclone-forecaster/results/eval_20261216T064500Z
```

### Resume Commands for Blocked Items
1. **Held-out multi-basin ADCIRC validation:** Pull S3 GESTOFS/STOFS-2D-Global storm cubes (`batch_orchestrator.py`), fetch DEM/ERA5 (`gee_ingestion.py`), interpolate (`mesh_interpolator.py --overwrite`), train native 19ch weights (`train.py --epochs 15 --batch-size 2`), then run `eval_rollout.py --benchmark --split val --checkpoint ai_engine/checkpoints/global_surge_unet_best.pt`.
2. **Repo 1 (`cyclone-forecaster` parametric impact backend):** Clone `https://github.com/SrimannarayanP/cyclone-forecaster` locally to inspect `backend/main.py` and `backend/algorithms/surge_inundation.py`.

## 7. Claim Ledger (ETH Zurich Research Fellowship Application)

| Proposed Application Claim | Exact Evidence File | Denominator | Split | Mandatory Caveat |
| :--- | :--- | :--- | :--- | :--- |
| On an Odisha winter tide hindcast, the adapted 14ch->19ch surrogate reduces elevation RMSE vs persistence at +1h (6.66 vs 25.22 cm) and +6h (22.60 vs 115.80 cm). | `summary.csv` | N=1 storm (1 window), 34288 wet ocean cells | `in_sample_exploratory` | In-sample training file; calm tide (not cyclone surge); adapted 14ch->19ch checkpoint with 2,880 zero-padded weights; total elevation vs MSL. |
| Negative result: at +24h on the calm periodic tide baseline, persistence (6.29 cm RMSE) outperforms the autoregressive rollout (27.59 cm RMSE, -338.78%). | `summary.csv` | N=1 storm (1 window), 34538 wet ocean cells | `in_sample_exploratory` | ~24h tidal periodicity makes persistence a strong baseline on calm tides while 288-step rollout accumulates drift; held-out storm generalization unmeasured (val=0). |
| A 24-hour (288 micro-step) 256x256 rollout at batch size 1 runs in 3.5675 s median (3.7074 s p95) using 1341.15 MiB peak GPU VRAM on an RTX 4050 Laptop GPU. | `runtime.csv` | 20 timed repeats (3 warmups), batch_size=1 | Inference benchmark | Excludes disk I/O, DEM/meteo fetching, and plotting; measured on laptop GPU (6140.5 MiB VRAM) in float32. |
| Held-out multi-basin cyclone surge accuracy and physics-loss ablations are not yet measured because only 1 calm-tide training tensor and 1 legacy 14ch checkpoint exist locally. | `manifest.json` | 0 val storms, 0 data-only baselines | `val` (blocked) | Blocking gap: multi-storm GESTOFS ingestion and native 19ch training/ablation runs must complete before claiming out-of-sample cyclone skill. |
