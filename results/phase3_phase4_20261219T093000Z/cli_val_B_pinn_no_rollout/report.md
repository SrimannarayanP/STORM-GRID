# STORM-GRID paired evaluation

Generated 2026-12-19T11:56:00.681783+00:00 from revision `3d6cc12d530fd555ff73dfcad25705569a9e8cbf`.
Mode `direct` on `val` with origin 36.
Checkpoint `global_surge_unet_best.pt` has input shape [64, 19, 3, 3] and SHA-256 `93e33535c2f817f2e55fc272801e803a8389a25c8f652abc710d8bced5f83fd3`.
Load status `loaded`. Weight mode `strict_native`.
File counts are 3 train, 1 validation and 1 test.


## Paired elevation errors in centimetres

| Lead (h) | Cohort | Storms / Windows | Valid Ocean Cells (Excluded) | Model RMSE (cm) | Persist RMSE (cm) | Rel RMSE Red (%) | Model MAE (cm) | Persist MAE (cm) | Model Bias (cm) | Persist Bias (cm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 34.94 | 43.31 | +19.33% | 33.85 | 41.12 | -22.02 | -33.76 |
| +6h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 147.69 | 172.56 | +14.41% | 138.30 | 163.52 | -126.80 | -154.96 |
| +12h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 28.83 | 26.41 | -9.15% | 25.87 | 16.88 | +10.53 | -12.98 |
| +24h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 30.20 | 20.22 | -49.38% | 25.57 | 17.40 | +6.37 | +1.81 |

## Evidence

Per-window errors and cell counts are in `metrics.csv`. Storm-weighted summaries are in `summary.csv`.
See `manifest.json` for provenance, split checks, bootstrap availability and commands.
