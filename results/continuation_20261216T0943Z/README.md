# STORM-GRID local continuation · 16 December 2026

**One exploratory Odisha calm-tide hindcast. No held-out storm skill estimate.** The harmonic fit had the lowest mean spatial elevation RMSE. Reused all saved neural scores from [the prior run](../phase1_phase2_20261216T072000Z/phase1_phase2_manifest.json). Only the corrected inputs required a new full inference pass on the local RTX 4050. No full training, upload, push or paid compute.

## Results at +24 hours

Each entry averages per-window spatial RMSE in cm. Rows within a cohort use identical targets and reference masks.

| Cohort | Windows | Saved adapted model | Corrected inputs, same model | Persistence | Causal harmonic |
|---|---:|---:|---:|---:|---:|
| All origins | 162 | 14.7252 | 14.6845 | 16.7377 | unavailable for 36 |
| History available | 126 | 13.9690 | 13.9177 | 17.6158 | 4.6991 |
| Same target times across leads, history available | 103 | 13.3114 | 13.2722 | 16.9777 | 4.0446 |

The paired change was −0.0513 cm, with lower error on 76 of 126 windows. Overlap, one simulation and simultaneous changes to winds and inferred currents preclude an independent skill or attribution claim. The learned residual was only smoke-tested. See [lead table](coverage_and_rmse.csv), [GPU pairs](paired_correction.csv) and [row checks](row_checks.json).

- **Coverage.** All 3,888 distinct origin/lead pairs and UTC times checked. At lead L the 162 origins 0–161 cover target indices L through 161+L. Only 138+L lie in 24–185. That entire target set exists only at +24. Intersecting leads gives 24–162 (139 times), or 60–162 (103 times) for the three methods. No missing tails were imputed.
- **Drift.** On the 139 common targets, saved model RMSE rose from 5.14 at +1 to 13.07 at +6, fell at every lead +7 through +10 to 12.60, then reached 14.36 at +24. The straight-line slope was +0.2163 cm/h. Adding M2 and K1 terms gave a +0.4497 cm/h linear coefficient. Neither establishes monotonic growth or a physical cause. Phase bins use a centered derivative and full-record mean for retrospective description only.
- **Scoring.** Of 34,538 finite negative-topography cells, 34,264–34,538 passed both origin and target finite reference, |h| ≤ 50 m and water depth > 0.05 m. Target wetness affects scoring only. Masks can vary with origin even for common targets. Peak scoring intersects masks across the window. Training data loss uses static ocean, while physics uses prior wet depth. The saved PDE statistic includes smoothness regularization. Its range was 2.294845e-09 to 1.102946e-07 and its +24 mean was 3.127601e-08.
- **History.** Refit M2, S2, K1, O1 plus intercept from the start through each origin on static ocean, including shallow cells. All 3,024 eligible rows agreed within 4.28e-11 cm. Persistence agreed within 1.43e-14 cm. The minimum is 36 elapsed hours (37 hourly samples). At 35 hours the design condition number was 30.53, below the separate limit of 50. The largest accepted value was 24.56.

## Inputs and leakage

[Tensor comparison and hashes](tensor_audit.json) · [Future perturbation test](legacy_velocity.json) · [GPU log](corrected_gpu.log)

- Raw, wind and structured times matched hourly from 2023-01-11 19 through 2023-01-19 12. UTC and a January 12 00Z cycle are consistent with the product schedule. The old files lack explicit timezone, cycle, original key, units and vertical datum evidence. Treat zeta as combined water level in metres by convention. There is no local separate tide or surge-only target. NOAA describes the [MSL product fields and forecast periods](https://noaa-gestofs-pds.s3.amazonaws.com/README.html) and [ADCIRC and GFS forcing](https://repository.library.noaa.gov/view/noaa/72262/noaa_72262_DS1.pdf). Exact forcing and topography datum alignment for this cube remain unknown.
- The structured grid increases east and north. Geographic rasters have descending latitude. Old winds equalled the 84–88°E, 18–22°N source by array index on a shifted grid. Maximum longitude/latitude offsets were 0.05384°/0.10041°. Bilinear remapping changed wind U/V by RMS 0.2165/0.2487 m/s. The ERA5 origin is inferred. Future retrospective weather remains a hindcast limitation. No same-cycle weather was established for Odisha. All pressure was fallback 101325 Pa, giving zero pressure deficit.
- Both raw velocity components were zero. The old synthetic solver reproduced both saved currents exactly. Adding 0.10 m to ocean elevation at index 37 changed index 36 U/V by up to 0.01784/0.01685 m/s. Time smoothing and centered differences leaked future elevation. Replaced them with spatial smoothing and backward differences, with initial tendency zero. Currents remain synthetic.
- The independent rebuild used nearest values for 940 ocean cells outside the node hull. Elevation differed by >1e-5 m at 275 spatial cells, maximum 1.117 m. Its cause remains unresolved. The matched cube therefore preserves original h, topography, pressure, coordinates and times and recomputes winds and causal currents. Both cubes are separate under `ai_engine/data/audit_20261216T0943Z/{raw_rebuild,matched}`.
- Analytic tests covered node-to-grid elevation and velocity, reversed forcing axes, exact timestamps, hPa conversion and missing values. Gaps, unsupported units, out-of-coverage weather and missing wet mesh data fail explicitly. Completely absent weather can produce flagged calm defaults. Strict experiments reject fallbacks.

## Checkpoint and model changes

Local history at `119cb8a` has a 40 s loss default and stale comment. Its six-channel trainer explicitly passes 3600/12 = 300 s at lines 130–137 and evaluation uses 12 substeps. The 19-channel trainer at `a5d088e` also uses 300 s. Current training, physics, validation, forcing and inference share 12 × 300 s per hour. This describes the surrogate. The actual epoch-10 training step, split, scales and channel semantics remain **unknown**. The filename and 49 float32 tensors, including input [64,14,3,3], carry no training configuration.

The exploratory adapter assumes topo and U/V wind at 0–2 with first-layer factors 8000/4000 and 85/50. Channels 3–7 add (101325−MSL)/12000 and latitude/longitude sine and cosine with 2,880 zero weights. Tides 3–10 move to 8–15 with a phase rotation at 86°E. State 11–13 moves to 16–18 with h scaled by 12/10 and velocity scale 5 m/s unchanged. The reference-longitude first layer passed a synthetic equivalence check. Scaling the elevation head by 10/12 before tanh does not guarantee equal physical outputs.

Direct mode remains the default. Residual mode fits once through the origin and adds a learned absolute normalized elevation correction to the extrapolated harmonic at each substep. Both modes retain bounded incremental U/V. The reconstructed total state feeds recurrence, losses and paired evaluation. Hidden state resets per origin or batch and carries through the prefix and subsequent hours. Short or invalid history fails explicitly or is skipped in baseline scoring. Residual mode requires versioned weights with matching mode, scales, periods and step. It is available in training and the paired benchmark. The legacy all-windows and live forecast paths remain direct.

## Bay of Bengal pilot and blockers

Ran the existing local verifier first. [Sandbox DNS failures](initial_verifier.json) and [host retry](host_verifier.json) were access diagnostics. ERDDAP was unreachable. S3 answered but the old verifier parsed a truncated preview. Fixed pagination and historical prefixes, then checked [listings](s3_inventory.json) and [33 file headers and time axes](verified_headers.jsonl). The first header pass hit unrelated mesh counter conflicts. The successful retry omitted those counters.

[Per-event coverage](source_coverage.csv) separates eight 00Z cycles checked from five sampled. CWL, HTP and SWL each had 186 hourly elevations and matching U/V coverage from −5 through +180 hours. Sitrang splits velocity into 6 and 180 hours. GFS f000 and f180 indexes contained MSL pressure and both 10 m winds. Intermediate coverage is unverified beyond downloaded records.

- [Five regional samples](source_samples/manifest.json) contain 128 nodes each at 00Z and 01Z only. They pair modeled ADCIRC elevation and source currents with same-cycle GFS f000/f001 pressure in Pa and winds in m/s sampled at the nearest 0.25° point. These are model products. Equivalence to the exact forcing consumed by ADCIRC remains unknown.
- [Five 16×16 grids](pilot/grid_manifest.json) were interpolated inside the node hull with native depth, positive down relative to the geoid. All 256 cells per grid are ocean. Coverage of the coast, peak storm period and geoid-to-MSL offsets require verification. Extending a landfall-day cycle by itself may miss the peak after 36 hours of history.
- Canonical split before windows gave Dana, Fengal and Michaung for training, Midhili for validation, Remal for test. **Zero usable windows.** Two timestamps fall short of 49 for training or 61 for +24 evaluation. Both the [legacy cube](experiments.json) and [pilot](pilot/experiments.json) failed preflight. [Strict validation refused the legacy checkpoint](pilot/validation_refusal.md). No test storm was scored.

## Work record

Started on local master `3d6cc12` with dirty tracked files and untracked Carbon scripts including benchmark, phase evaluation, source verifier and benchmark tests. All were available locally. No GitHub replacement. [File changes](changes.csv) compare against the starting working tree. Old results, weights, credentials and existing edits were retained.

[20 baseline tests](baseline_tests.log) and [32 final tests](tests.log) passed. [CPU](smoke_cpu.json) and [RTX 4050](smoke_cuda.json) ran both modes on synthetic 16×16 fixtures with physics and progressive rollout, four updates per mode per device, two validation epochs, strict reload and two hours of paired inference. Smoke weights were temporary. Fresh offline runs reproduced the row checks and lead table byte for byte and rebuilt all five grids.

[Resume commands and experiment settings](RESUME.md) · [SHA-256 checksums](SHA256SUMS)
