# STORM-GRID paired evaluation

Generated 2026-12-19T11:59:22.788154+00:00 from revision `3d6cc12d530fd555ff73dfcad25705569a9e8cbf`.
Mode `direct` on `val` with origin 36.
Checkpoint `global_surge_unet_best.pt` has input shape [64, 19, 3, 3] and SHA-256 `34e64925212268486a38b8d70711461d3dd56062bfecf3bebe590aba6aa1fd5b`.
Load status `loaded`. Weight mode `strict_native`.
File counts are 3 train, 1 validation and 1 test.


## Paired elevation errors in centimetres

| Lead (h) | Cohort | Storms / Windows | Valid Ocean Cells (Excluded) | Model RMSE (cm) | Persist RMSE (cm) | Rel RMSE Red (%) | Model MAE (cm) | Persist MAE (cm) | Model Bias (cm) | Persist Bias (cm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| +1h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 31.56 | 43.31 | +27.13% | 30.57 | 41.12 | -17.82 | -33.76 |
| +6h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 127.79 | 172.56 | +25.95% | 118.87 | 163.52 | -107.96 | -154.96 |
| +12h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 35.01 | 26.41 | -32.58% | 31.51 | 16.88 | +13.20 | -12.98 |
| +24h | fixed_complete_0_to_24h | 1 / 1 | 36012 (0) | 47.54 | 20.22 | -135.17% | 41.43 | 17.40 | +17.47 | +1.81 |

## Evidence

Per-window errors and cell counts are in `metrics.csv`. Storm-weighted summaries are in `summary.csv`.
See `manifest.json` for provenance, split checks, bootstrap availability and commands.
