# STORM-GRID paired evaluation

Generated 2026-12-16T11:10:56.456036+00:00 from revision `3d6cc12d530fd555ff73dfcad25705569a9e8cbf`.
Mode `direct` on `val` with origin 36.
Checkpoint `surge_unet_weights_epoch_10.pt` has input shape [64, 14, 3, 3] and SHA-256 `399bfbe71ab788510a5d9723f4fbc7a979ea3732f051737bfc1d9ae050da8138`.
Load status `refused`. Weight mode `unavailable`.
File counts are 3 train, 1 validation and 1 test.

- `UNVERIFIED_TRAINING_SPLIT` Validation requires a versioned native checkpoint.
- `BLOCKED_CHECKPOINT_INCOMPATIBLE` Strict weight verification refused surge_unet_weights_epoch_10.pt: 'down1.conv.0.weight' shape [64, 14, 3, 3] != [64, 19, 3, 3]. Adapting 14ch->19ch zero-initializes 2880 parameters (channels 3..7: p_deficit, sin_lat, cos_lat, sin_lon, cos_lon). Pass --allow-adapted-14to19 only for explicitly labeled adapted exploratory runs.


## Evidence

Per-window errors and cell counts are in `metrics.csv`. Storm-weighted summaries are in `summary.csv`.
See `manifest.json` for provenance, split checks, bootstrap availability and commands.
