# STORM-GRID paired evaluation

Generated 2026-12-19T12:03:34.478227+00:00 from revision `3d6cc12d530fd555ff73dfcad25705569a9e8cbf`.
Mode `direct` on `val` with origin 36.
Checkpoint `global_surge_unet_best.pt` has input shape [64, 19, 3, 3] and SHA-256 `34341481bddf986873fe16a4d9a95d8b1ed1ba3753b72b06394bda4a494258dc`.
Load status `loaded`. Weight mode `strict_native`.
File counts are 3 train, 1 validation and 1 test.


## Paired elevation errors in centimetres

| Lead (h) | Cohort | Storms / Windows | Valid Ocean Cells (Excluded) | Model RMSE (cm) | Persist RMSE (cm) | Rel RMSE Red (%) | Model MAE (cm) | Persist MAE (cm) | Model Bias (cm) | Persist Bias (cm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 37.96 | 43.31 | +12.35% | 36.53 | 41.12 | -26.83 | -33.76 |
| +6h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 157.31 | 172.56 | +8.84% | 148.63 | 163.52 | -139.47 | -154.96 |
| +12h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 32.06 | 26.41 | -21.39% | 22.47 | 16.88 | -22.37 | -12.98 |
| +24h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 29.89 | 20.22 | -47.83% | 17.96 | 17.40 | -12.66 | +1.81 |

## Evidence

Per-window errors and cell counts are in `metrics.csv`. Storm-weighted summaries are in `summary.csv`.
See `manifest.json` for provenance, split checks, bootstrap availability and commands.
