# STORM-GRID paired evaluation

Generated 2026-12-19T11:52:37.509870+00:00 from revision `3d6cc12d530fd555ff73dfcad25705569a9e8cbf`.
Mode `direct` on `val` with origin 36.
Checkpoint `global_surge_unet_best.pt` has input shape [64, 19, 3, 3] and SHA-256 `64ad294117a99c15c5cacb9245aab5beed331966eb55d38362b8183f0308c31b`.
Load status `loaded`. Weight mode `strict_native`.
File counts are 3 train, 1 validation and 1 test.


## Paired elevation errors in centimetres

| Lead (h) | Cohort | Storms / Windows | Valid Ocean Cells (Excluded) | Model RMSE (cm) | Persist RMSE (cm) | Rel RMSE Red (%) | Model MAE (cm) | Persist MAE (cm) | Model Bias (cm) | Persist Bias (cm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 35.22 | 43.31 | +18.68% | 34.10 | 41.12 | -22.44 | -33.76 |
| +6h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 149.27 | 172.56 | +13.50% | 140.05 | 163.52 | -128.82 | -154.96 |
| +12h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 25.57 | 26.41 | +3.19% | 22.37 | 16.88 | +3.47 | -12.98 |
| +24h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 28.75 | 20.22 | -42.22% | 24.74 | 17.40 | +7.30 | +1.81 |

## Evidence

Per-window errors and cell counts are in `metrics.csv`. Storm-weighted summaries are in `summary.csv`.
See `manifest.json` for provenance, split checks, bootstrap availability and commands.
