# Cyclone Forecaster & STORM-GRID Evaluation Report

- **Generated (UTC):** `2026-12-16T06:47:50.902157+00:00`
- **Git Commit (`STORM-GRID`):** `3d6cc12d530fd555ff73dfcad25705569a9e8cbf` (`origin = https://github.com/SrimannarayanP/STORM-GRID.git`)
- **Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6140.5 MiB VRAM), Python `3.14.4`, PyTorch `2.14.1+cu130`
- **Evaluation Split Mode:** `val`

## 1. Two-Repository Resolution (PRD §1)

- **Repo 1 (`https://github.com/SrimannarayanP/cyclone-forecaster`, Puri parametric impact pipeline):** **BLOCKED (`MISSING_REPO_CHECKOUT`)**. Not cloned or mounted under `/home/sriman` or `/tmp` (`backend/main.py` and `backend/algorithms/surge_inundation.py` absent locally; `frontend/` is empty). Although local terrain GeoTIFFs exist (`srtm_puri.tif`, `bathymetry_bay_of_bengal.tif`, `puri_unified_mesh.tif`), the parametric backend was not executed or rebuilt.
- **Non-comparability Rule:** Hazard inundation polygons (cyclone-forecaster backend) and 2D sea-surface elevation grids (STORM-GRID) measure different physical quantities and must never be compared via RMSE or speedup claims.
- **Repo 2 (`STORM-GRID`, learned surrogate):** Mounted in `/home/sriman/cyclone-forecaster/ai_engine/`. Zero scientific model files or checkpoints were modified.

## 2. P0 Audit Summary (PRD §2)

- **Primary Checkpoint:** `surge_unet_weights_epoch_10.pt` | SHA-256: `399bfbe71ab788510a5d9723f4fbc7a979ea3732f051737bfc1d9ae050da8138` | Epoch: `10` (from 10 consecutive hourly-epoch checkpoints saved `2026-11-03 14:22Z..14:49Z`; **0 training log files found on disk**).
- **Weight Compatibility:** Checkpoint has `7,090,435` float32 parameters with 14-channel input conv `(64, 14, 3, 3)`. Current `RecurrentSurgeUNet(in_channels=19)` has `7,093,315` parameters. Strict key names match (`0` missing, `0` unexpected), but `down1.conv.0.weight` mismatches `(64, 14, 3, 3)` vs `(64, 19, 3, 3)`. Under `--split val` strict mode, loading is **refused**. Under explicit `--allow-adapted-14to19`, `load_checkpoint_flexible` rotates 8 tidal channels via SO(2) around `86.0E` and **zero-pads `2,880` weights** (`down1.conv.0.weight[:, 3:8]`) for `p_deficit, sin_lat, cos_lat, sin_lon, cos_lon` (`weight_mode = refused`).
- **Baseline B (data-only neural checkpoint) & Ablation Checkpoints:** **UNAVAILABLE** locally (no data-only or non-pushforward checkpoints exist).
- **Target Provenance & Datum:** `structured_surge_20230112.nc` (SHA-256 `fac180da74239e9d3167abb7e6ee497c28a52258ab8e2918aae60f6e559db15b`) interpolates `zeta` from NOAA `GESTOFS / STOFS-2D-Global` operational ADCIRC (`unstructured_surge_20230112.nc`, `1,714` nodes, `186` hourly steps `2023-01-11T19:00Z` to `2023-01-19T12:00Z`). Values represent **simulated combined total water elevation (tide + meteorological residual) relative to model MSL**, not pure surge residual and not tide-gauge observations. Catalogued as `CalmTide_Legacy` (`NI_tide_20230112_odisha`, max 10m wind `7.98 m/s` from ERA5 hindcast, uniform fallback `msl = 101325 Pa`); `surge_u, surge_v` are synthesized fallback currents from `mesh_interpolator.py` (raw ADCIRC `u-vel/v-vel` were `0.0`).
- **Split & Leakage Audit:** Stratified split over available structured tensors (`N = 1` file) yields **`train = 1` (`162` 24h windows), `val = 0`, `test = 0`**. Strict held-out validation is therefore **BLOCKED (`BLOCKED_NO_VALIDATION_STORMS`)**; `20230112` is never re-split into a fake test set. Any rollout on `20230112` is labeled **`in_sample_exploratory` (calm-tide hindcast)**.

## 6. Reproducible Commands & Resume Blockers

```bash
# Unit tests (all synthetic fixtures isolated in TemporaryDirectory)
/home/sriman/cyclone-forecaster/venv/bin/python -m unittest discover -s /home/sriman/cyclone-forecaster/ai_engine/tests -v

# Primary strict held-out validation audit (verifies strict refusal + 0-val blocker)
/home/sriman/cyclone-forecaster/venv/bin/python /home/sriman/cyclone-forecaster/ai_engine/eval_rollout.py --benchmark --split val --checkpoint /home/sriman/cyclone-forecaster/ai_engine/checkpoints/surge_unet_weights_epoch_10.pt --start-t 0 --seed 42 --hours 24 --output-dir /home/sriman/cyclone-forecaster/results/eval_20261216T064500Z/val_strict_audit

# Exploratory in-sample + runtime + P1 sensitivity benchmark
/home/sriman/cyclone-forecaster/venv/bin/python /home/sriman/cyclone-forecaster/ai_engine/eval_rollout.py --benchmark --split in-sample-exploratory --allow-adapted-14to19 --checkpoint /home/sriman/cyclone-forecaster/ai_engine/checkpoints/surge_unet_weights_epoch_10.pt --start-t 0 --seed 42 --hours 24 --extended-horizons 48 72 --run-runtime --run-sensitivity --output-dir /home/sriman/cyclone-forecaster/results/eval_20261216T064500Z/val_strict_audit
```

### Resume Commands for Blocked Items
1. **Held-out multi-basin ADCIRC validation:** Pull S3 GESTOFS/STOFS-2D-Global storm cubes (`batch_orchestrator.py`), fetch DEM/ERA5 (`gee_ingestion.py`), interpolate (`mesh_interpolator.py --overwrite`), train native 19ch weights (`train.py --epochs 15 --batch-size 2`), then run `eval_rollout.py --benchmark --split val --checkpoint ai_engine/checkpoints/global_surge_unet_best.pt`.
2. **Repo 1 (`cyclone-forecaster` parametric impact backend):** Clone `https://github.com/SrimannarayanP/cyclone-forecaster` locally to inspect `backend/main.py` and `backend/algorithms/surge_inundation.py`.

## 7. Claim Ledger (ETH Zurich Research Fellowship Application)

| Proposed Application Claim | Exact Evidence File | Denominator | Split | Mandatory Caveat |
| :--- | :--- | :--- | :--- | :--- |
| Held-out multi-basin cyclone surge accuracy and physics-loss ablations are not yet measured because only 1 calm-tide training tensor and 1 legacy 14ch checkpoint exist locally. | `manifest.json` | 0 val storms, 0 data-only baselines | `val` (blocked) | Blocking gap: multi-storm GESTOFS ingestion and native 19ch training/ablation runs must complete before claiming out-of-sample cyclone skill. |
