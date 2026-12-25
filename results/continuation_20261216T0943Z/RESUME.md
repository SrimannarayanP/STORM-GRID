# Reproduction and resume

Run in Bash from the local checkout. These commands use the existing virtual environment. A fresh scratch directory protects previous outputs.

```bash
cd /home/sriman/cyclone-forecaster
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/stormplot PYTHONDONTWRITEBYTECODE=1
R=results/continuation_20261216T0943Z
W=ai_engine/data/audit_20261216T0943Z
S=results/phase1_phase2_20261216T072000Z
D=$(mktemp -d)
sha256sum --check --quiet "$R/SHA256SUMS"
venv/bin/python -m unittest discover -s ai_engine/tests -v
cp "$R/paired_correction.csv" "$D/"
venv/bin/python ai_engine/audit_saved_rows.py "$S" "$D"
cmp "$R/coverage_and_rmse.csv" "$D/coverage_and_rmse.csv"
cmp "$R/row_checks.json" "$D/row_checks.json"
venv/bin/python ai_engine/ingestion/pilot_grid.py "$R/source_samples" "$R/depths" "$D/grids"
venv/bin/python ai_engine/storm_experiments.py --tensor-dir "$D/grids" --output "$D/preflight"
venv/bin/python ai_engine/storm_experiments.py --output "$D/legacy"
```

Both dry runs write eight planned arms with blockers. Check strict validation separately. The command below should refuse the legacy checkpoint and exit 2.

```bash
venv/bin/python ai_engine/eval_rollout.py --benchmark --mode direct --split val --tensor-dir "$W/pilot_grids" --start-t 36 --hours 24 --checkpoint ai_engine/checkpoints/surge_unet_weights_epoch_10.pt --output-dir "$D/refusal" --extended-horizons
```

Optional synthetic smoke checks use temporary checkpoints. Run the CUDA line only with local GPU access.

```bash
CUDA_VISIBLE_DEVICES="" venv/bin/python ai_engine/tests/smoke_modes.py cpu "$D/smoke_cpu.json"
venv/bin/python ai_engine/tests/smoke_modes.py cuda "$D/smoke_cuda.json"
```

## Archive work

Use the cached files above first. The following optional network commands reproduce the listing, header and regional sample stages in new directories. Inspect each report before moving to the next stage. Public NOAA byte ranges can transfer substantially more than the final sample sizes.

```bash
venv/bin/python ai_engine/ingestion/verify_bob_pilot_sources.py --output "$D/inventory.json"
venv/bin/python ai_engine/ingestion/check_bob_fields.py "$D/inventory.json" "$D/headers.jsonl"
venv/bin/python ai_engine/ingestion/bob_sample.py "$D/headers.jsonl" "$D/samples"
venv/bin/python ai_engine/ingestion/pilot_grid.py "$D/samples" "$D/depths" "$D/grids2" --fetch-depth
```

The longer extension was tested with mocked reads only. It reuses the two verified hours and checks missing GFS indexes before adding hours 2–60 on the same nodes. This can involve gigabytes of compressed source chunks. Use the same command to resume completed storms. Review storm timing and grid location first. For coastal skill work, select cycles with the storm inside the scoring interval and obtain coastal coverage, compatible vertical references and verified forcing. Changing cycles or nodes requires new source and depth checks.

```bash
venv/bin/python ai_engine/ingestion/bob_sample.py --reuse "$R/source_samples" --through-hour 60 "$R/verified_headers.jsonl" "$W/extended_samples"
venv/bin/python ai_engine/ingestion/pilot_grid.py "$W/extended_samples" "$R/depths" "$W/extended_grids"
venv/bin/python ai_engine/storm_experiments.py --tensor-dir "$W/extended_grids" --output "$W/matrix"
```

## Conditional experiments

No full experiment ran. Use only after confirming valid storm inputs, relevant time and spatial coverage, canonical splits and an empty blockers list in the new preflight. A clean numerical preflight alone cannot verify storm relevance or datum alignment. Keep the test storm untouched.

The eight arms pair direct and residual modes with A (data only), B (physics), C (progressive rollout), D (both). Physics weight is 0 or 1e-2. The no-gradient prefix is zero or batch index modulo 1 + min(11, 2 × zero-based epoch). One hour is differentiated per batch. Each arm starts from scratch, seed 42, batch 2, 15 epochs, AdamW 2e-4 with cosine schedule to 2e-5, same starts at indices ≥36 and 12-hour validation. Updates match. Progressive rollout takes additional forward passes. Outputs are isolated by mode and arm. Execution checks the saved plan, file hashes, split and destination paths.

```bash
venv/bin/python ai_engine/storm_experiments.py --tensor-dir "$W/extended_grids" --output "$W/matrix" --execute
```

For paired +24 validation after training, require at least 61 hourly samples for each validation file. The empty extended horizon list prevents requests for later times.

```bash
for mode in direct residual
do
  for arm in A_data_no_rollout B_pinn_no_rollout C_data_pushforward D_pinn_pushforward
  do
    venv/bin/python ai_engine/eval_rollout.py --benchmark --mode "$mode" --tensor-dir "$W/extended_grids" --split val --start-t 36 --hours 24 --seed 42 --checkpoint "$W/matrix/$mode/$arm/global_surge_unet_best.pt" --output-dir "$W/eval-$mode-$arm" --extended-horizons
  done
done
```

## Odisha rebuild only if inputs or correction change

The saved paired CSV is sufficient for the offline checks. These optional commands rebuild both tensors and rerun corrected inference only, requiring local CUDA for the second step. Retain the original saved model rows for pairing.

```bash
venv/bin/python ai_engine/odisha_audit.py prepare "$D/odisha" "$D/new_scores"
venv/bin/python ai_engine/odisha_audit.py compare "$D/odisha" "$D/new_scores" --saved "$S"
venv/bin/python ai_engine/audit_saved_rows.py "$S" "$D/new_scores"
```
