# Global Relocatable Cyclone Storm-Surge Forecaster (STORM-GRID Spherical PINN)

A **Global Physics-Informed Neural Network (PINN) Hydrodynamic Surrogate** that predicts 2D coastal storm-surge water elevation and depth-averaged ocean currents $(\zeta, u, v)$ for **tropical and extratropical cyclones anywhere on Earth** on a relocatable `4° × 4°` (`256 × 256`, ~`1.74 km` coastal resolution) spherical patch—running a full 24-hour (`288` micro-step) autoregressive rollout in **`3.21–3.25 s` median latency** (`3.32 s` p95) within **`1340.4 MiB` (~`1.31 GiB`) peak GPU VRAM** on a single `NVIDIA GeForce RTX 4050 Laptop GPU`.

> **Current Research Status (Phases 0–4 Complete):** End-to-end verified across exploratory calm-tide multi-window diagnostics (**Phases 0–1**), forensic future-leakage and coordinate-alignment audits (**Phase 2**), operational NOAA `STOFS-2D-Global` + same-cycle `GFS 0.25°` Bay of Bengal cyclone ingestion with zero synthetic fallbacks (**Phase 3**), and a controlled `2 × 2` native 19-channel `Physics Loss × Pushforward Curriculum` GPU ablation suite evaluated against Persistence and Causal Harmonic OLS baselines (**Phase 4**). All `35` unit & regression tests pass; both positive and negative results are reported transparently in [Section 6](#6-research-progression-forensic-audits--experimental-results-phases-04).

---

## Table of Contents
1. [The Aim: Why This Exists & Why a Relocatable Patch?](#1-the-aim-why-this-exists--why-a-relocatable-patch)
2. [End-to-End Architecture & Dataflow](#2-end-to-end-architecture--dataflow)
3. [Complete Repository Map & Code Reading Order](#3-complete-repository-map--code-reading-order)
4. [Master Dictionary of Constants, Schemas & All 19 Neural Channels](#4-master-dictionary-of-constants-schemas--all-19-neural-channels)
5. [Mathematical Formulations & Exact Code Bridges](#5-mathematical-formulations--exact-code-bridges)
   - [5.1 Spherical Geometry, Antimeridian Wrapping & Coriolis (`config.py`)](#51-spherical-geometry-antimeridian-wrapping--coriolis-configpy)
   - [5.2 Delaunay Mesh Projection & Causal Coastline-Agnostic Poisson + Ekman Currents (`mesh_interpolator.py`)](#52-delaunay-mesh-projection--causal-coastline-agnostic-poisson--ekman-currents-mesh_interpolatorpy)
   - [5.3 Equilibrium Tides, Causal Harmonic Regression, Residual Mode & $SO(2)$ Rotation (`harmonics.py`, `surge_dataset.py`, `surge_unet.py`)](#53-equilibrium-tides-causal-harmonic-regression-residual-mode--so2-rotation-harmonicspy-surge_datasetpy-surge_unetpy)
   - [5.4 Recurrent ConvLSTM U-Net & CFL-Bounded Micro-Stepping (`surge_unet.py`)](#54-recurrent-convlstm-u-net--cfl-bounded-micro-stepping-surge_unetpy)
   - [5.5 Pushforward Curriculum, Spherical Shallow-Water PINN Loss & 2×2 Ablation Matrix (`train.py`)](#55-pushforward-curriculum-spherical-shallow-water-pinn-loss--22-ablation-matrix-trainpy)
   - [5.6 Live Global Forecasting & Holland (1980) Parametric Cyclone Vortex (`live_forecast.py`, `predict_global.py`)](#56-live-global-forecasting--holland-1980-parametric-cyclone-vortex-live_forecastpy-predict_globalpy)
6. [Research Progression, Forensic Audits & Experimental Results (Phases 0–4)](#6-research-progression-forensic-audits--experimental-results-phases-04)
   - [6.1 Phases 0 & 1 — Calm-Tide Baseline Audit, 162-Window Evaluation & Drift Decomposition](#61-phases-0--1--calm-tide-baseline-audit-162-window-evaluation--drift-decomposition)
   - [6.2 Phase 2 & Continuation — Forensic Data-Integrity Audit & Causal Bug Fixes](#62-phase-2--continuation--forensic-data-integrity-audit--causal-bug-fixes)
   - [6.3 Phase 3 — Verified Bay of Bengal Operational Cyclone Dataset (`5` Landfalling Cyclones)](#63-phase-3--verified-bay-of-bengal-operational-cyclone-dataset-5-landfalling-cyclones)
   - [6.4 Phase 4 — Controlled `2 × 2` Native 19-Channel GPU Ablation (`Physics Loss × Pushforward Curriculum`)](#64-phase-4--controlled-2--2-native-19-channel-gpu-ablation-physics-loss--pushforward-curriculum)
7. [Setup, Reproducible Experiments & Operational Forecast CLI](#7-setup-reproducible-experiments--operational-forecast-cli)

---

## 1. The Aim: Why This Exists & Why a Relocatable Patch?

### The Physical Problem
In landfalling hurricanes, typhoons, and cyclones, **coastal storm surge**—not wind—is historically the primary cause of catastrophic loss of life and coastal destruction. Storm surge arises from 4 coupled mechanisms:
1. **Wind Stress Setup**: Cyclonic surface winds pile water onto shallow continental shelves and funnel it into concave bays and estuaries (scaling inversely with water depth $H$).
2. **Inverted-Barometer Suction**: Intense low atmospheric pressure in the cyclone eye lifts the sea surface upward (~`1 cm` of sea-surface dome per `1 hPa = 100 Pa` drop below `1013.25 hPa`—up to `>1 m` in Category-5 super-typhoons).
3. **Coriolis / Ekman Deflection**: Planetary rotation deflects wind-driven transport **to the right** in the Northern Hemisphere ($f > 0$) and **to the left** in the Southern Hemisphere ($f < 0$), trapping coastal Kelvin/shelf waves along landfall coastlines.
4. **Non-Linear Astronomical Tide Interaction**: Storm surge interacts non-linearly with local semi-diurnal and diurnal lunar/solar tides via total depth $H = \zeta - z_{\text{topo}}$ and quadratic bottom friction.

### Why a Relocatable $4^\circ \times 4^\circ$ ($256 \times 256$) Spherical Patch?
Operational numerical storm-surge solvers like **NOAA STOFS-2D-Global (ADCIRC)** integrate the Shallow-Water Equations across ~`15 million` unstructured finite-element nodes on HPC supercomputers. Conversely, a uniform global Cartesian grid at coastal-resolving `1.74 km` spacing would require `~23,000 × 11,500` pixels per micro-step—exceeding multi-GPU cluster memory.

Instead, this engine implements a **Movable Spherical Lens (`DomainPatch`)**:
- Fixes a sharp **`256 × 256` grid spanning `4.0° × 4.0°`** (~`445 km × 445 km`, resolving shelves, bays, straits, and barrier islands at ~`1.74 km` pixel pitch).
- **Relocates anywhere on Earth** across all **6 WMO Tropical Cyclone Basins** (North Atlantic, Eastern/Western North Pacific, North/South Indian, South Pacific/Australia).
- Explicitly feeds **local spherical geometry, planetary spin ($f$), air-pressure deficit, and longitude-phased tidal potentials** into both the neural network and the governing PDE loss so a single lightweight model (`~1.31 GiB` peak inference VRAM on RTX 4050) can be applied across hemispheres, latitudes, tidal regimes, and the `±180°` Pacific Date Line.

---

## 2. End-to-End Architecture & Dataflow

```mermaid
flowchart TD
    subgraph A1["A1. Global Multi-Basin ETL"]
        CAT["global_catalog.py (52 Seed Events / 6 WMO Basins + Canonical Storm Split)"] --> S3["batch_orchestrator.py (NOAA STOFS-2D-Global S3 ADCIRC Slicer)"]
        CAT --> GEE["gee_ingestion.py (Copernicus GLO-30 + ETOPO1 + ERA5 Wind & MSLP)"]
        GEE --> FALL["Zero-Auth Fallbacks (ERDDAP ETOPO 2022 + Open-Meteo ERA5)"]
        S3 --> INTERP["mesh_interpolator.py (Delaunay + Causal Poisson/Ekman Fallback + Meteo Regrid)"]
        GEE --> INTERP
        FALL --> INTERP
        INTERP --> GTENS["Global Training Cubes (structured_surge_*.nc)"]
        GTENS <--> HF["hf_archive.py (Manifest Builder & HF Dataset Sync)"]
    end

    subgraph A2["A2. Verified Operational Cyclone ETL (Phase 3)"]
        BOB_CHK["verify_bob_pilot_sources.py + check_bob_fields.py"] --> BOB_SMP["bob_sample.py + pilot_grid.py (Header/Depth Audits)"]
        BOB_CHK --> BOB_ING["bob_cyclone_ingest.py (73h Pre-Landfall CWL/Vel/HTP/SWL + GFS 0.25 deg)"]
        BOB_ING --> BTENS["Strict Cyclone Tensors (bob_cyclone_tensors/structured_surge_*.nc)"]
    end

    subgraph B["B. 19-Channel Spherical PINN & Dual Prediction Modes"]
        HARM["harmonics.py (Causal >=36h 4-Constituent OLS Tide)"] --> DS["surge_dataset.py (16 Forcing Ch + 5-min Substeps)"]
        GTENS --> DS
        BTENS --> DS
        DS --> UNET["surge_unet.py (Direct or Residual GroupNorm U-Net + ConvLSTM)"]
        UNET --> TRN["train.py (Strict Gate + Pushforward + Spherical Shallow-Water PDE Loss)"]
        TRN --> RUN["storm_experiments.py + phase3_phase4_runner.py (2x2 Matched Ablations)"]
    end

    subgraph C["C. Evaluation, Forensic Audits & Live Operational CLI"]
        RUN --> EV["benchmark_eval.py + phase3_phase4_eval.py (Paired Metrics, Baselines, VRAM)"]
        GTENS --> AUD["phase1_phase2_eval.py + odisha_audit.py + audit_saved_rows.py"]
        ACT["live_forecast.py (NHC/IBTrACS/GDACS + GFS/Holland Vortex + STOFS Init)"] --> CLI["predict_global.py (--list-active | --storm | --lat/--lon | --grib)"]
        TRN -->|"global_surge_unet_best.pt"| CLI
        CLI --> OUT["Geo-Referenced Forecast NetCDF + 4-Horizon Diagnostic Maps"]
    end
```

---

## 3. Complete Repository Map & Code Reading Order

All `32` Python modules live under `ai_engine/` and follow this execution order:

| Order | File | Stage | Core Responsibility |
| :---: | :--- | :--- | :--- |
| **1** | [config.py](file:///home/sriman/cyclone-forecaster/ai_engine/config.py) | Foundation | Planetary constants, Cat-5 scaling limits, channel counts, `NC_COMP`, and antimeridian-safe `DomainPatch`. |
| **2** | [global_catalog.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/global_catalog.py) | Global Ingestion | `52`-event 6-basin seed catalog (`StormEvent`), live NOAA IBTrACS sync, canonical storm ID resolver, and leak-free `split_by_canonical_storm_id`. |
| **3** | [batch_orchestrator.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/batch_orchestrator.py) | Global Ingestion | Multi-process HTTP range-request slicer extracting regional unstructured `zeta`, `u-vel`, `v-vel`, and companion fields from `s3://noaa-gestofs-pds`. |
| **4** | [gee_ingestion.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/gee_ingestion.py) | Global Ingestion | Per-patch static topography (`Copernicus GLO-30` + `ETOPO1` or `ERDDAP ETOPO 2022`) and hourly `wind_u, wind_v, msl` (`GEE ERA5` or `Open-Meteo`). |
| **5** | [hf_archive.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/hf_archive.py) | Global Ingestion | Builds variable-level provenance `manifest.json` (basin/hemisphere catalog) and syncs tensors/checkpoints with a private Hugging Face Dataset repo. |
| **6** | [verify_bob_pilot_sources.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/verify_bob_pilot_sources.py) | Phase 3 BoB Ingestion | Paginated S3 inventory verifier checking `STOFS-2D-Global` historical prefixes and cycle availability for Bay of Bengal cyclones. |
| **7** | [check_bob_fields.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/check_bob_fields.py) | Phase 3 BoB Ingestion | Reads only NetCDF headers, time axes, and GFS `.idx` indexes for candidate cycles without downloading full multi-GB files. |
| **8** | [bob_sample.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/bob_sample.py) | Phase 3 BoB Ingestion | Extracts matched regional ADCIRC (`cwl`, `cwl.vel`) and same-cycle GFS `0.25°` samples with resumable hour extension. |
| **9** | [pilot_grid.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/pilot_grid.py) | Phase 3 BoB Ingestion | Verifies SHA-256 digests, attaches native ADCIRC bathymetry depth, and builds interior test grids within the mesh convex hull. |
| **10** | [bob_cyclone_ingest.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/bob_cyclone_ingest.py) | Phase 3 BoB Ingestion | Full operational BoB builder producing `73h` pre-landfall `256 × 256` strict cyclone cubes (`CWL + Vel + HTP + SWL` + same-cycle `GFS 0.25°`). |
| **11** | [mesh_builder.py](file:///home/sriman/cyclone-forecaster/ai_engine/processing/mesh_builder.py) | Spatial Processing | Standalone GeoTIFF CRS alignment, bilinear resampling, and land-over-ocean raster fusion (`MeshBuilder`). |
| **12** | [mesh_interpolator.py](file:///home/sriman/cyclone-forecaster/ai_engine/processing/mesh_interpolator.py) | Spatial Processing | Delaunay projection to `256 × 256`, automatic bilinear weather coordinate realignment, and **causal** 2D Poisson + Coriolis Ekman fallback velocity solver. |
| **13** | [assimilation_pipeline.py](file:///home/sriman/cyclone-forecaster/ai_engine/processing/assimilation_pipeline.py) | Spatial Processing | Decodes raw WMO `GRIB2` / `NetCDF` forecasts (`cfgrib`/`eccodes`), computes hurricane-capped wind stress, and regrids `[0, 360]` grids onto any `DomainPatch`. |
| **14** | [harmonics.py](file:///home/sriman/cyclone-forecaster/ai_engine/models/harmonics.py) | Model & Tides | Causal per-origin 4-constituent (`M2, S2, K1, O1` + mean) OLS tidal regression requiring `>=36h` history and condition number `<=50`. |
| **15** | [surge_dataset.py](file:///home/sriman/cyclone-forecaster/ai_engine/models/surge_dataset.py) | Model & Tides | `HydroDataset` (LRU-cached 12h windows, optional matched `>=36h` history & residual coefficients) and `build_forcing_seq` (`5-min` 16ch forcing sequences). |
| **16** | [surge_unet.py](file:///home/sriman/cyclone-forecaster/ai_engine/models/surge_unet.py) | Model & Tides | `RecurrentSurgeUNet` (`19 → 3` channels, `GroupNorm`, `ConvLSTMCell`, activation checkpointing), `direct`/`residual` modes, versioned `model_spec`, and $SO(2)$ `14 → 19` loader. |
| **17** | [train.py](file:///home/sriman/cyclone-forecaster/ai_engine/train.py) | Training | Zero-VRAM pushforward curriculum, `bfloat16` AMP, `AutoregressivePINNLoss`, `EXPERIMENT_CONFIGS` (`A/B/C/D`), and `validate_strict_cyclone_training_files`. |
| **18** | [storm_experiments.py](file:///home/sriman/cyclone-forecaster/ai_engine/storm_experiments.py) | Training | Preflight verifier and frozen launcher for matched `direct`/`residual` × `physics` × `pushforward` (`8`-arm) experiment matrices. |
| **19** | [phase3_phase4_runner.py](file:///home/sriman/cyclone-forecaster/ai_engine/phase3_phase4_runner.py) | Training | Preflight verifier and isolated-subprocess GPU orchestrator for Phase 3/4 matched `2 × 2` (`A, B, C, D`) trainings. |
| **20** | [eval_rollout.py](file:///home/sriman/cyclone-forecaster/ai_engine/eval_rollout.py) | Eval & Audits | Quick 24-hour rollout evaluator/plotter and CLI front-end routing `--benchmark` calls to `benchmark_eval.py`. |
| **21** | [benchmark_eval.py](file:///home/sriman/cyclone-forecaster/ai_engine/benchmark_eval.py) | Eval & Audits | Reproducible paired evaluator vs Persistence/Harmonic with strict weight-compatibility refusal, wet/dry masking, leak checks, GPU latency/VRAM, and perturbation sensitivity. |
| **22** | [phase1_phase2_eval.py](file:///home/sriman/cyclone-forecaster/ai_engine/phase1_phase2_eval.py) | Eval & Audits | All-162-window evaluation, drift vs $M_2/K_1$ tidal periodicity decomposition, and Phase 2 data-integrity/pilot feasibility audit. |
| **23** | [phase3_phase4_eval.py](file:///home/sriman/cyclone-forecaster/ai_engine/phase3_phase4_eval.py) | Eval & Audits | Multi-arm Phase 3/4 evaluator computing CWL, nearshore `<40 m`/`<10 m`, SWL storm-surge residual, peak/timing errors, decomposed PDE residuals, and figures. |
| **24** | [odisha_audit.py](file:///home/sriman/cyclone-forecaster/ai_engine/odisha_audit.py) | Eval & Audits | Reproduces the `20230112` Odisha wind-alignment + causal-velocity correction and pairs scores directly to saved GPU rows. |
| **25** | [audit_saved_rows.py](file:///home/sriman/cyclone-forecaster/ai_engine/audit_saved_rows.py) | Eval & Audits | Offline verifier checking all `3,888` (`162 × 24`) origin/lead pairs, timestamps, masks, harmonic fits, and byte-reproducible CSV tables. |
| **26** | [live_forecast.py](file:///home/sriman/cyclone-forecaster/ai_engine/ingestion/live_forecast.py) | Live Forecasting | Multi-agency active global cyclone tracker (`NHC`, `IBTrACS-ACTIVE`, `GDACS`), live `GFS 0.25°` fetcher, STOFS S3 ocean initializer, and Holland (1980) vortex generator. |
| **27** | [predict_global.py](file:///home/sriman/cyclone-forecaster/ai_engine/predict_global.py) | Live Forecasting | End-to-end operational CLI (`--list-active`, `--storm`, `--lat/--lon`, `--date`, `--grib`, `--synthetic-vmax`). |
| **28** | [test_global_pipeline.py](file:///home/sriman/cyclone-forecaster/ai_engine/tests/test_global_pipeline.py) | Tests | `6` tests: antimeridian wrapping, catalog coverage, 4-coast Poisson symmetry, NH/SH Ekman flip, tidal invariance, and Holland/GRIB regridding. |
| **29** | [test_eval_benchmark.py](file:///home/sriman/cyclone-forecaster/ai_engine/tests/test_eval_benchmark.py) | Tests | `14` tests: metric math, masking, storm-leakage/alias detection, strict weight refusal, causal harmonic recovery, coordinate realignment, and peak metrics. |
| **30** | [test_storm_continuation.py](file:///home/sriman/cyclone-forecaster/ai_engine/tests/test_storm_continuation.py) | Tests | `12` tests: causal residual microsteps, checkpoint compatibility, $SO(2)$ first-layer equivalence, velocity causality, reversed axes, and paged S3 inventory. |
| **31** | [test_phase3_phase4.py](file:///home/sriman/cyclone-forecaster/ai_engine/tests/test_phase3_phase4.py) | Tests | `3` tests: causal per-hour interpolation & strict validation, matched `2 × 2` init parity & native loading, and SWL residual / decomposed PDE sum. |
| **32** | [smoke_modes.py](file:///home/sriman/cyclone-forecaster/ai_engine/tests/smoke_modes.py) | Tests | Standalone synthetic CPU/CUDA smoke test running `direct` and `residual` modes through training, reload, and paired inference. |

*(Repository housekeeping note: `ai_engine/requirements.txt` and `ai_engine/requirements-etl.txt` are currently identical dependency snapshots; `frontend/` is an empty placeholder directory; `data_pipeline/data/` holds legacy GeoTIFF copies duplicated inside `ai_engine/data/raw/`.)*

---

## 4. Master Dictionary of Constants, Schemas & All 19 Neural Channels

### 4.1 Planetary & Fluid Constants (`config.py`, `train.py`)

| Code Identifier | Math Symbol | Value & Units | Physical Origin & Role |
| :--- | :---: | :--- | :--- |
| `R_EARTH_M` | $R$ | $6{,}371{,}000.0\text{ m}$ | Mean spherical radius of Earth; converts angular $(\Delta\phi, \Delta\lambda)$ to meters $(\Delta y, \Delta x)$. Earth is slightly squashed at the poles by 0.3% (`6378 km` equator vs. `6357 km` pole), so treating it as a sphere of radius `6371 km` is accurate to ~0.15% while keeping grid math simple. |
| `OMEGA_EARTH` | $\Omega$ | $7.2921159 \times 10^{-5}\text{ rad s}^{-1}$ | Earth's sidereal rotation rate $\frac{2\pi}{86{,}164.09\text{ s}}$; drives Coriolis vorticity $f = 2\Omega\sin\phi$. |
| `STD_ATM_PA` | $P_{\text{std}}$ | $101{,}325.0\text{ Pa}$ | Standard sea-level atmospheric pressure (`1013.25 hPa`); zero-deficit baseline for inverted-barometer suction. |
| `GRAVITY` | $g$ | $9.81\text{ m s}^{-2}$ | Gravitational acceleration driving barotropic free-surface wave speed $c = \sqrt{gH}$ and slope restoring force $-g\nabla\zeta$. |
| `RHO_AIR` | $\rho_a$ | $1.225\text{ kg m}^{-3}$ | Standard marine surface air density in wind shear stress $\boldsymbol{\tau}_w = \rho_a C_d \lVert\mathbf{W}\rVert\mathbf{W}$. |
| `RHO_WATER` | $\rho_w$ | $1025.0\text{ kg m}^{-3}$ | Seawater density (~`35 ppt` salinity); scales wind acceleration $\frac{\boldsymbol{\tau}_w}{\rho_w H}$ and pressure gradient $-\frac{\nabla P}{\rho_w}$. |
| `manning_n` | $n$ | $0.02\text{ s m}^{-1/3}$ | Manning seabed roughness coefficient in quadratic bottom friction $\frac{g n^2 \mathbf{u}\lVert\mathbf{u}\rVert}{H^{4/3}}$. |
| `dry_tolerance` | $H_{\text{dry}}$ | $0.05\text{ m}$ | `5 cm` total water column threshold separating active wet cells ($H > H_{\text{dry}}$) from dry land in PDE and scoring masks. |
| `J2000_EPOCH` | $t_{\text{J2000}}$ | `2000-01-01T00:00:00Z` | Fixed astronomical UTC reference epoch so tidal phase $\frac{2\pi t}{P_k}$ stays coherent across all years without `float64` precision loss. |

### 4.2 Normalization Scales & Grid Hyperparameters (`config.py`)

| Code Identifier | Math Symbol | Value | Physical Justification |
| :--- | :---: | :--- | :--- |
| `GRID_RES` | $N_y, N_x$ | `256` | Spatial tensor height & width (`256 × 256 = 65,536` cells; divisible by $2^3 = 8$ for 3 U-Net pooling stages). |
| `DEFAULT_SPAN_DEG` | $\Delta\Phi, \Delta\Lambda$ | `4.0°` | Angular patch width & height (~`445 km` N–S, giving $\Delta y \approx 1744\text{ m}$). |
| `SUBSTEPS_PER_HOUR` | $N_{\text{sub}}$ | `12` | Micro-steps per 1-hour meteorological frame (`DT_SECONDS = 3600 / 12 = 300 s = 5 min`). |
| `MAX_TOPO` | $Z_{\max}$ | `8000.0 m` | Normalizes deep subduction trenches (`-8000 m`) and coastal relief into `[-1, 1]`. |
| `MAX_WIND` | $W_{\max}$ | `85.0 m/s` | Normalizes Category-5 super-typhoon / hurricane 10m winds (~`165 kt` / `306 km/h`). |
| `MAX_PRESSURE_DEFICIT` | $\Delta P_{\max}$ | `12,000.0 Pa` | Normalizes central eye pressure drops up to `120 hPa` (down to `893 hPa`). |
| `MAX_SURGE` | $\zeta_{\max}$ | `12.0 m` | Normalizes extreme global storm tide + astronomical spring tide peaks. |
| `MAX_VEL` | $U_{\max}$ | `5.0 m/s` | Normalizes extreme barotropic coastal jet and inlet currents. |

### 4.3 Structured NetCDF Dataset Schema (`structured_surge_{event_id}.nc`)

Every processed training cube and forecast file stores **7 core `float32` variables** over coordinates `(time: T, y: 256, x: 256)`:
- `topo(y, x)` $[\text{m}]$: Unified elevation $z_b$ (**negative** below sea level, e.g. `-2000 m`; **positive** on dry land, e.g. `+15 m`). Resting depth is $H_0 = -z_b$; total water depth is $H = \zeta - z_b$.
- `surge_h(time, y, x)` $[\text{m}]$: Free-surface combined water elevation $\zeta$ relative to Model MSL (astronomical tide + non-tidal storm surge).
- `surge_u(time, y, x)` $[\text{m s}^{-1}]$: Zonal (eastward) depth-averaged barotropic water velocity $u$.
- `surge_v(time, y, x)` $[\text{m s}^{-1}]$: Meridional (northward) depth-averaged barotropic water velocity $v$.
- `wind_u(time, y, x)` $[\text{m s}^{-1}]$: Zonal (eastward-blowing) 10-meter wind component $W_x$.
- `wind_v(time, y, x)` $[\text{m s}^{-1}]$: Meridional (northward-blowing) 10-meter wind component $W_y$.
- `msl(time, y, x)` $[\text{Pa}]$: Mean Sea-Level Atmospheric Pressure $P_{\text{atm}}$.

**Phase 3 Strict Operational Cyclone Companion Fields & Provenance Gates (`bob_cyclone_tensors/structured_surge_*.nc`):**
- `tide_htp(time, y, x)` $[\text{m}]$: Operational ADCIRC harmonic tide reference (`fields.htp.nc`).
- `surge_residual_h(time, y, x)` $[\text{m}]$: Operational ADCIRC non-tidal storm-surge residual (`fields.swl.nc`), satisfying exact algebraic closure `surge_h - tide_htp - surge_residual_h = 0.0000 cm`.
- Mandatory NetCDF provenance attributes checked by `validate_strict_cyclone_training_files` (`train.py`):
  `velocity_is_synthetic_fallback = 0`, `has_true_adcirc_vel = 1`, `msl_is_fallback_constant = 0`, `wind_is_zero_fallback = 0`, `forcing_units_declared = 1`, `topo_is_synthetic = 0`, `weather_source = 'GFS'`, `elevation_datum = 'Model_MSL_combined_water_level'`, `event_type = 'cyclone'`, and matched forecast cycle `adcirc_cycle_utc == weather_cycle_utc`.

### 4.4 Complete 19-Channel Neural Input Tensor `x_t` (`(Batch, 19, 256, 256)`)

At every 5-minute micro-step, `RecurrentSurgeUNet.single_step_forward` concatenates `curr_forces` (`16` channels) and `curr_fluid` (`3` channels):

| Ch Index | Tensor Slice | Formula | Typical Range | Physical Meaning supplied to `Conv2d` & `PINNLoss` |
| :---: | :--- | :---: | :---: | :--- |
| **0** | `curr_forces[:, 0]` | $z_b / Z_{\max}$ | `[-1.0, +0.5]` | Normalized bathymetry/topography (`< 0` defines wet ocean mask). |
| **1** | `curr_forces[:, 1]` | $W_x(t) / W_{\max}$ | `[-1.0, +1.0]` | Linearly sub-stepped 10m eastward wind forcing. |
| **2** | `curr_forces[:, 2]` | $W_y(t) / W_{\max}$ | `[-1.0, +1.0]` | Linearly sub-stepped 10m northward wind forcing. |
| **3** | `curr_forces[:, 3]` | $(P_{\text{std}} - P_{\text{atm}}(t)) / \Delta P_{\max}$ | `[-0.2, +1.0]` | Atmospheric pressure deficit $\Delta P_{\text{def}}$ (eye suction dome). |
| **4** | `curr_forces[:, 4]` | $\sin\phi$ | `[-1.0, +1.0]` | Exact normalized Coriolis parameter $\frac{f}{2\Omega}$ (`>0` NH, `<0` SH). |
| **5** | `curr_forces[:, 5]` | $\cos\phi$ | `[0.10, +1.0]` | Spherical zonal pixel compression ratio $\frac{\Delta x(\phi)}{\Delta x_{\text{eq}}}$. |
| **6** | `curr_forces[:, 6]` | $\sin\lambda$ | `[-1.0, +1.0]` | Antimeridian-smooth global longitude coordinate (sine). |
| **7** | `curr_forces[:, 7]` | $\cos\lambda$ | `[-1.0, +1.0]` | Antimeridian-smooth global longitude coordinate (cosine). |
| **8, 9** | `curr_forces[:, 8:10]` | $\sin\theta_{M_2}, \cos\theta_{M_2}$ | `[-1.0, +1.0]` | Principal lunar semi-diurnal tide ($P = 12.4206\text{ h}, m = 2$). |
| **10, 11** | `curr_forces[:, 10:12]` | $\sin\theta_{S_2}, \cos\theta_{S_2}$ | `[-1.0, +1.0]` | Principal solar semi-diurnal tide ($P = 12.0000\text{ h}, m = 2$). |
| **12, 13** | `curr_forces[:, 12:14]` | $\sin\theta_{K_1}, \cos\theta_{K_1}$ | `[-1.0, +1.0]` | Lunisolar declinational diurnal tide ($P = 23.9345\text{ h}, m = 1$). |
| **14, 15** | `curr_forces[:, 14:16]` | $\sin\theta_{O_1}, \cos\theta_{O_1}$ | `[-1.0, +1.0]` | Principal lunar diurnal tide ($P = 25.8193\text{ h}, m = 1$). |
| **16** | `curr_fluid[:, 0]` | $\zeta_t / \zeta_{\max}$ | `[-1.0, +1.0]` | Previous micro-step sea-surface elevation state. |
| **17** | `curr_fluid[:, 1]` | $u_t / U_{\max}$ | `[-1.0, +1.0]` | Previous micro-step eastward barotropic velocity state. |
| **18** | `curr_fluid[:, 2]` | $v_t / U_{\max}$ | `[-1.0, +1.0]` | Previous micro-step northward barotropic velocity state. |

---

## 5. Mathematical Formulations & Exact Code Bridges

### 5.1 Spherical Geometry, Antimeridian Wrapping & Coriolis (`config.py`)

#### 1. Rotating the Date-Line Branch Cut ($S^1$ Quotient Arithmetic)
For any patch centered at $\lambda_0 = \text{center\_lon}$, `DomainPatch.wrap_lon` rotates the `360°` branch cut to the **antipodal meridian** $\lambda_0 \pm 180^\circ$ on the opposite side of Earth:

$$\lambda_{\text{local}}(\lambda) = \lambda_0 + \Big((\lambda - \lambda_0 + 180^\circ) \bmod 360^\circ - 180^\circ\Big) \in [\lambda_0 - 180^\circ, \, \lambda_0 + 180^\circ)$$

Because Python's `%` performs floored modulo (always returning `[0, 360)`), `[-180, 180]` and `[0, 360]` sources map identically onto a strictly monotonic local window (e.g., `[177.2°, 181.2°]` across Fiji) with zero seam artifacts. External WGS84 servers that reject longitudes `> 180°` receive 2 split boxes from `bbox_segments_wgs84(buffer_deg=0.05)` and are stitched via `wrap_lon`.

#### 2. Spherical Metric Spacings & Coriolis Parameter
Discretizing $ds^2 = R^2 d\phi^2 + R^2 \cos^2\phi \, d\lambda^2$ over `N × N` grid points yields:

$$\Delta y = R \, \Delta\phi \quad (\approx 1744\text{ m}), \qquad \Delta x(\phi_i) = R \cos(\phi_i) \, \Delta\lambda, \qquad f(\phi_i) = 2\Omega \sin(\phi_i)$$

`DomainPatch.metric_spacings_m()` returns `(dx_row_m, dy_m)` with `center_lat` clamped inside `[-82°, +82°]` and `dx_row_m >= 200.0 m` to prevent polar singularities. `DomainPatch.coriolis_f()` returns shape `(256, 1)` (`>0` NH, `0` Equator, `<0` SH).

---

### 5.2 Delaunay Mesh Projection & Causal Coastline-Agnostic Poisson + Ekman Currents (`mesh_interpolator.py`)

#### 1. Vectorized Barycentric Delaunay Regridding & Automatic Meteo Realignment
Unstructured ADCIRC files provide scattered 1D node coordinates $\{(x_m, y_m)\}$ and time series $\zeta(t, m)$. `TensorInterpolator.interpolate_file` evaluates barycentric linear weights once across all variable/time slices via `scipy.interpolate.LinearNDInterpolator`, filling exterior ocean corners via `NearestNDInterpolator`. During meteorological fusion, `_load_meteo_forcing_with_provenance` handles descending latitude axes, verifies exact hourly timestamps and units (`Pa` / `hPa`), and **bilinearly regrids any source/patch coordinate mismatch `> 1e-4°`** (fixing the `5.6–11.2 km` offset discovered in the Phase 2 audit).

#### 2. Causal Fallback 2D Elliptic Poisson + Ekman Solver (Used Only When `fields.cwl.vel.nc` Is Absent)
When raw S3 archives omit depth-averaged velocities (`u-vel, v-vel`), `synthesize_global_velocities` reconstructs fallback currents from static bathymetry and prior/current elevation only—**never peeking at future timestamps**:
- Uses **spatial-only** Gaussian smoothing `sigma=(0, 1.5, 1.5)` (no temporal smoothing) and **causal backward finite differences** $\frac{\partial \zeta}{\partial t} \approx \frac{\zeta_t - \zeta_{t-1}}{\Delta t}$ (`np.diff(..., prepend=h_smooth[:1])`) so future elevations never leak backward into forecast origins.
- Solves the coastline-agnostic depth-weighted 2D Poisson equation via pre-factorized SuperLU (`scipy.sparse.linalg.splu`):

$$-\nabla \cdot \big(H_0(y, x) \nabla\psi(t, y, x)\big) = \frac{\partial \zeta(t, y, x)}{\partial t} \quad \text{on } \Omega_{\text{wet}}$$

  with automatic zero-normal-flux Neumann coastlines ($H_0 \frac{\partial\psi}{\partial n} = 0$) and open-ocean Dirichlet edges ($\psi_{\text{ext}} = 0$).
- Adds dual-hemisphere $2 \times 2$ Coriolis Ekman wind-stress + barotropic slope/pressure-gradient balance:

$$\begin{bmatrix} r & -f(\phi) \\ f(\phi) & r \end{bmatrix} \begin{bmatrix} u \\ v \end{bmatrix} = \begin{bmatrix} F_x \\ F_y \end{bmatrix} \implies u = \frac{r F_x + f F_y}{r^2 + f^2}, \qquad v = \frac{r F_y - f F_x}{r^2 + f^2}$$

*(All Phase 3 Bay of Bengal cyclone cubes use **true operational ADCIRC velocities** from `fields.cwl.vel.nc`, so `velocity_is_synthetic_fallback = 0`.)*

---

### 5.3 Equilibrium Tides, Causal Harmonic Regression, Residual Mode & $SO(2)$ Rotation (`harmonics.py`, `surge_dataset.py`, `surge_unet.py`)

#### 1. Longitudinally Phased Equilibrium Tidal Channels
For each constituent $(P_k, m_k) \in \{M_2 (12.4206\text{ h}, 2), S_2 (12.0000\text{ h}, 2), K_1 (23.9345\text{ h}, 1), O_1 (25.8193\text{ h}, 1)\}$:

$$\theta_k(t, \lambda) = \frac{2\pi \, t_{\text{J2000}}}{P_k} + m_k \lambda_{\text{rad}}$$

Adding $m_k \lambda_{\text{rad}}$ makes the astronomical phase invariant to longitude rather than locked to UTC.

#### 2. Causal Per-Origin Harmonic Tidal Regression (`harmonics.py`)
Used both as a strong **non-neural benchmark baseline** and as the fixed tidal scaffold in **`--mode residual`** training. At forecast origin $t_0$, `fit_history` / `origin_coefficients` fits a 9-parameter OLS design matrix (intercept + $\cos/\sin$ for $M_2, S_2, K_1, O_1$) **strictly on causal past elevations** $\tau = t - t_0 \le 0$:

$$\hat{\zeta}_{\text{harm}}(t_0 + \Delta t, y, x) = \beta_0 + \sum_{k=1}^{4} \left[ a_k \cos\!\left(\frac{2\pi \Delta t}{P_k}\right) + b_k \sin\!\left(\frac{2\pi \Delta t}{P_k}\right) \right]$$

- **Conditioning Guard**: Requires **`>= 36` elapsed hours** (`37` hourly samples) and design-matrix condition number $\kappa(\mathbf{X}) \le 50.0$ (in Phase 1, `start_t = 35` yielded $\kappa = 30.53$, while all accepted windows `start_t >= 36` satisfied $\kappa \le 24.56$).
- `hourly_tide(beta, step_hour)` extrapolates the frozen origin coefficients forward at all `12` five-minute substeps without ever refitting on future observations.

#### 3. Dual Prediction Modes (`direct` vs. `residual`) & Versioned Checkpoints
- **`direct` mode (default, used in Phase 4 `2 × 2` ablations):** Predicts bounded incremental updates to total water elevation and currents $(\zeta, u, v)$.
- **`residual` mode (`--mode residual`, implemented & smoke-tested):** Keeps the same bounded incremental updates for $(u, v)$ while replacing $\zeta$ with the extrapolated causal harmonic tide plus a learned absolute normalized residual correction:
  $$\frac{\hat{\zeta}_\tau}{\zeta_{\max}} = \left(\frac{\hat{\zeta}_{\text{harm},\tau}}{\zeta_{\max}} + \tanh(\text{head}_0)\right) M_{\text{wet}}$$
  Checkpoints store a versioned `model_spec` payload (`version, mode, dt_seconds, substeps, scales, periods, min_history_hours`); `checkpoint_state` refuses mismatched mode, timestep, or scaling loads.

#### 4. Exact $SO(2)$ Phase Rotation for Legacy 14-Channel Checkpoints (`load_checkpoint_flexible`)
Legacy 14-channel weights trained at Odisha ($\lambda_0 = 86.0^\circ$) multiply UTC-only $(\sin\omega_k t, \cos\omega_k t)$. Letting $\alpha_k = m_k \lambda_0$:

$$w'_s = w_s \cos\alpha_k + w_c \sin\alpha_k, \qquad w'_c = -w_s \sin\alpha_k + w_c \cos\alpha_k$$

combined with first-layer scale ratios (`8000/4000` bathy, `85/50` wind, `12/10` $\zeta$ input, `10/12` $\zeta$ output). **Important caveat:** This adapter zero-pads **`2,880` weights** (`down1.conv.0.weight[:, 3:8]`) for `p_deficit, sin_lat, cos_lat, sin_lon, cos_lon`. Strict `val`/`test` evaluation **refuses** adapted 14-channel checkpoints (`CheckpointCompatibilityError`); the exploratory `27.59 cm` `+24h` RMSE reported earlier applies strictly to the in-sample Odisha calm-tide hindcast (`20230112`, `start_t = 0`) under explicit `--allow-adapted-14to19`.

---

### 5.4 Recurrent ConvLSTM U-Net & CFL-Bounded Micro-Stepping (`surge_unet.py`)

- **3-Stage GroupNorm Encoder** (`256 → 128 → 64 → 32`, channels `19 → 64 → 128 → 256`, `7,093,315` total parameters): `padding_mode='replicate'` + `GroupNorm(8)` (invariant to `batch_size = 2` statistics skew and deterministic across activation checkpointing).
- **Bottleneck `ConvLSTMCell` (`32 × 32`, `256` hidden channels)**: Maintains spatial wave memory $(\mathbf{h}_\tau, \mathbf{c}_\tau)$ across multi-hour rollouts.
- **Checkerboard-Free Bilinear Decoder** (`32 → 64 → 128 → 256`): `Upsample('bilinear') + Conv2d(3×3)` with skip connections (`d3, d2, d1`) to keep PDE spatial derivatives smooth.
- **CFL-Safe Micro-Step Residual Update** ($\Delta t = 300\text{ s}$, `12` steps/hour):

$$\mathbf{s}_{\tau} = \text{clamp}\Big(\mathbf{s}_{\tau-1} + 0.012 \cdot \tanh\big(\text{Conv}_{1\times 1}(\mathbf{u}_{3,\tau})\big) \odot M_{\text{wet}}, \; -1.0, \; +1.0\Big) \odot M_{\text{wet}}$$

  limiting max rise to `0.144 m` per 5 minutes (`1.73 m/hr`). Non-reentrant activation checkpointing keeps training and inference within `~1.31 GiB` peak GPU VRAM on an RTX 4050 Laptop GPU.

---

### 5.5 Pushforward Curriculum, Spherical Shallow-Water PINN Loss & 2×2 Ablation Matrix (`train.py`)

#### 1. Zero-VRAM Pushforward Curriculum & `EXPERIMENT_CONFIGS`
During epoch $e$, pushforward arms unroll $k = \text{batch\_idx} \bmod (1 + \min(11, 2e))$ prior hours under `torch.no_grad()` + `bfloat16` autocast (`0` extra autograd VRAM), detach $(\mathbf{s}_k, \mathbf{h}_k, \mathbf{c}_k)$, and backpropagate full `float32` loss over hour $k \to k + 1$. Canonical storm splitting (`split_by_canonical_storm_id`) groups storm aliases before windowing to guarantee zero storm leakage across `train`, `val`, and `test`.

| Preset ID | `pde_weight` | `enable_pushforward` | Description |
| :--- | :---: | :---: | :--- |
| `A_data_no_rollout` | `0.0` | `False` (`k = 0`) | Pure coastal-weighted data MSE, 1-hour teacher-forced |
| `B_pinn_no_rollout` | `1e-2` | `False` (`k = 0`) | Spherical Shallow-Water PINN loss, 1-hour teacher-forced |
| `C_data_pushforward` | `0.0` | `True` (`k <= 11`) | Pure data MSE with progressive pushforward unrolling |
| `D_pinn_pushforward` | `1e-2` | `True` (`k <= 11`) | Full Spherical PINN loss + progressive pushforward unrolling |

#### 2. Spherical Shallow-Water PDE Residuals (`AutoregressivePINNLoss`)
In `float32` physical SI units with total depth $H = \max(\zeta - z_b, 1.0\text{ m})$ and detached wet mask $M_{\text{wet}} = \mathbb{I}(H_{\text{prev}} > 0.05\text{ m})$:

$$R_{\text{mass}} = \frac{1}{\max(H, 5\text{ m})}\left[\frac{\zeta^\tau - \zeta^{\tau-1}}{\Delta t} + \frac{\partial (H u)}{\partial x} + \frac{1}{\cos\phi}\frac{\partial (H v \cos\phi)}{\partial y}\right]$$

$$\begin{aligned}
R_{\text{mom}, x} &= \frac{1}{g}\left[\frac{u^\tau - u^{\tau-1}}{\Delta t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} + g\frac{\partial \zeta}{\partial x} - \frac{1}{\rho_w}\frac{\partial (\Delta P_{\text{def}})}{\partial x} - f(\phi) v - \frac{\rho_a C_d W_x |\mathbf{W}|}{\rho_w H + 1} + \frac{g n^2 u |\mathbf{u}|}{H^{4/3} + 10^{-4}}\right] \\[6pt]
R_{\text{mom}, y} &= \frac{1}{g}\left[\frac{v^\tau - v^{\tau-1}}{\Delta t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + g\frac{\partial \zeta}{\partial y} - \frac{1}{\rho_w}\frac{\partial (\Delta P_{\text{def}})}{\partial y} + f(\phi) u - \frac{\rho_a C_d W_y |\mathbf{W}|}{\rho_w H + 1} + \frac{g n^2 v |\mathbf{u}|}{H^{4/3} + 10^{-4}}\right]
\end{aligned}$$

with hurricane-capped Large & Pond (1981) / Powell (2003) drag $C_d(|\mathbf{W}|) = \text{clip}(0.00049 + 0.000065|\mathbf{W}|, \, 0.0012, \, 0.0025)$, coastal-weighted data loss $w_{\text{coast}}(H_0) = M_{\text{wet}}(1 + 3 e^{-H_0 / 40\text{ m}})$, and:

$$\mathcal{L}_{\text{data}} = \frac{\langle (\hat{\zeta} - \zeta)^2 w_{\text{coast}} \rangle}{\langle w_{\text{coast}} \rangle} + 0.15\frac{\langle ((\hat{u} - u)^2 + (\hat{v} - v)^2) M_{\text{wet}} \rangle}{\langle M_{\text{wet}} \rangle}, \qquad \mathcal{L}_{\text{PDE}} = \langle (R_{\text{mass}} M_{\text{wet}})^2 \rangle + \langle (R_{\text{mom}, x} M_{\text{wet}})^2 \rangle + \langle (R_{\text{mom}, y} M_{\text{wet}})^2 \rangle + 0.01\,\mathcal{L}_{\text{smooth}}$$

---

### 5.6 Live Global Forecasting & Holland (1980) Parametric Cyclone Vortex (`live_forecast.py`, `predict_global.py`)

1. **Active Global Cyclone Discovery**: Queries **NOAA NHC (`CurrentStorms.json`)**, **NOAA IBTrACS-ACTIVE**, and **UN/EC GDACS Global TC GeoJSON**, deduplicating storm centers within `2.2°`.
2. **Meteorological Forcing**: Live `+0h..+72h` **Open-Meteo GFS `0.25°`**, historical **Open-Meteo ERA5**, local **WMO GRIB2** (`GribProcessor.regrid_to_patch`), or analytical **Holland (1980) vortex** (`--synthetic-vmax`):
   $$P(r) = P_c + (P_{\text{std}} - P_c)\exp\!\left[-\left(\frac{R_{\text{mw}}}{r}\right)^B\right], \qquad B = \text{clip}\!\left(\frac{\rho_a e V_{\max}^2}{P_{\text{std}} - P_c}, \; 1.05, \; 2.4\right)$$
   $$V_g(r) = \sqrt{\frac{B(P_{\text{std}} - P_c)}{\rho_a}\left(\frac{R_{\text{mw}}}{r}\right)^B \exp\!\left[-\left(\frac{R_{\text{mw}}}{r}\right)^B\right] + \left(\frac{r|f|}{2}\right)^2} - \frac{r|f|}{2}$$
   rotated by $\theta + s_{\text{hemi}}(\frac{\pi}{2} + 20^\circ)$ ($s_{\text{hemi}} = +1$ CCW in NH, `-1` CW in SH) with `0.85` marine boundary-layer reduction.
3. **Initial Ocean State**: Closest live `stofs_2d_glo` cycle from `s3://noaa-gestofs-pds`, or hydrostatic inverted-barometer cold start $h_0 = \frac{P_{\text{std}} - P_{\text{atm}}(t_0)}{\rho_w g} M_{\text{wet}}$.

---

## 6. Research Progression, Forensic Audits & Experimental Results (Phases 0–4)

All experiments below ran on **`NVIDIA GeForce RTX 4050 Laptop GPU` (`6140.5 MiB` VRAM)**, Python `3.14.4`, PyTorch `2.14.1+cu130`, at git baseline `3d6cc12`. Artifacts live under `results/`.

### 6.1 Phases 0 & 1 — Calm-Tide Baseline Audit, 162-Window Evaluation & Drift Decomposition

- **Subject & Provenance (`results/eval_20261216T064500Z/`, `results/phase1_phase2_20261216T072000Z/`):** The sole initial local cube `structured_surge_20230112.nc` (`NI_tide_20230112_odisha`, `186` hourly steps `2023-01-11T19:00Z..2023-01-19T12:00Z`) is an **in-sample calm astronomical winter tide** (max 10m wind `7.98 m/s`, constant fallback `msl = 101325 Pa`, synthesized velocities), NOT a cyclone event. The only legacy checkpoint (`surge_unet_weights_epoch_10.pt`, `14` channels, `7,090,435` params) was adapted via `load_checkpoint_flexible` (`2,880` zero-padded weights on channels `3..7`). Strict `val` evaluation properly refused it (`val = 0` storms).
- **Single-Window Anomaly Explained (`start_t = 0`, `in_sample_exploratory`):** On `start_t = 0`, the adapted model beat Persistence at `+1h` (`6.66` vs `25.22 cm`, `+73.60%`) and `+6h` (`22.60` vs `115.80 cm`, `+80.48%`), yet lost at `+24h` (`27.59` vs `6.29 cm`, `-338.78%`) because ~24-hour tidal periodicity lets Persistence land near the same phase while autoregressive rollout drifts.
- **All-Window Multi-Baseline Comparison (cm, Mean Spatial Elevation RMSE):**

| Lead | All Windows (`N = 162`) Model | All Windows (`N = 162`) Persist | Eligible (`N = 126`) Model | Eligible (`N = 126`) Persist | Eligible (`N = 126`) Causal Harmonic |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **+1h** | 5.58 | 15.80 | 4.93 | 14.35 | **2.68** |
| **+6h** | 13.53 | 62.71 | 12.49 | 58.51 | **3.49** |
| **+12h** | 13.10 | 20.86 | 12.53 | 22.11 | **3.87** |
| **+18h** | 14.23 | 61.30 | 13.69 | 56.79 | **4.00** |
| **+24h** | 14.73 | 16.74 | 13.97 | 17.62 | **4.70** |

  *Eligible cohort (`start_t = 36..161`, `cond <= 24.56`) skips `36` origins lacking `>=36h` history.* On calm tides, the 9-parameter causal harmonic OLS baseline outperformed both the adapted neural model (`13.97 cm`) and Persistence (`17.62 cm`) across every lead through `+24h` (and achieved `2.81 cm` pixel-wise peak MAE vs `10.93 cm` model and `54.62 cm` Persistence).
- **Drift vs. Periodicity Decomposition:** Across fixed targets (`t_target = 24..185`, `N = 162`), Model RMSE grew from `5.14 cm` (`+1h`) to `14.73 cm` (`+24h`) with linear drift **`+0.466 cm/h`** ($M_2$ periodic amplitude `1.45 cm`, $R^2 = 0.945$). On the strictly intersecting common-target set (`t_target = 24..162`, `N = 139`), the straight-line slope was **`+0.216 cm/h`** (**`+0.450 cm/h`** with $M_2 + K_1$ terms). Lead time explained `19.8%` of Model RMSE variance ($\eta^2$), whereas phase change $\Delta\phi$ dominated Persistence (`38.9%`).

---

### 6.2 Phase 2 & Continuation — Forensic Data-Integrity Audit & Causal Bug Fixes

Audit logs and reproducible checks live in `results/continuation_20261216T0943Z/` (`SHA256SUMS` verified):

1. **Future-Elevation Leakage Fixed in Fallback Velocity Solver (`mesh_interpolator.py`):** Perturbing `t = 37` ocean elevation by `+0.10 m` previously changed `t = 36` fallback currents `(u, v)` by up to **`0.01784 / 0.01685 m/s`** due to temporal smoothing and centered differences. Replaced with spatial-only smoothing `sigma=(0, 1.5, 1.5)` and causal backward differences (`prepend=h_smooth[:1]`).
2. **`5.6–11.2 km` Meteorological Coordinate Shift Fixed (`mesh_interpolator.py`):** Legacy `wind_20230112.nc` (`84–88°E, 18–22°N`) had been index-pasted onto a shifted structured grid (`dx = 0.05384°` ≈ `5.63 km`, `dy = 0.10041°` ≈ `11.17 km`). Automatic bilinear realignment changed RMS wind `(U, V)` by `0.2165 / 0.2487 m/s`.
3. **Paired Input-Correction Re-Evaluation (`3,888` rows = `162 × 24` verified byte-for-byte via `audit_saved_rows.py`):** Re-running the adapted model on causally corrected `20230112` inputs changed `+24h` RMSE by **`-0.0513 cm`** (`13.9690 → 13.9177 cm` across `N = 126`, lower on `76 / 126` windows; `14.7252 → 14.6845 cm` across `N = 162`; `13.3114 → 13.2722 cm` across `N = 103` common-target history-eligible windows). Harmonic refits agreed within `4.28e-11 cm` and Persistence within `1.43e-14 cm`.
4. **Hard Gates Added:** `split_by_canonical_storm_id` (prevents storm alias leakage), `validate_strict_cyclone_training_files` (blocks synthetic velocity/MSL/topo fallbacks and baseline tides), and `CheckpointCompatibilityError` (strict `val`/`test` refusal of legacy 14ch weights).

---

### 6.3 Phase 3 — Verified Bay of Bengal Operational Cyclone Dataset (`5` Landfalling Cyclones)

Built via `bob_cyclone_ingest.py` (`73h` pre-landfall operational cycles `f000..f072`, `STOFS-2D-Global` `CWL + Vel + HTP + SWL` + same-cycle `GFS 0.25°`, native ADCIRC depth, causal per-hour wet-node Delaunay interpolation, **`0` synthetic fallbacks**):

| Storm (`event_id`) | Cycle UTC | Patch (`4.0°`) | Ocean / Shelf `<40 m` | Min MSL (`hPa`) | Max Wind (`m/s`) | Peak SWL `t36..72` (`m`) | `CWL-HTP-SWL` Diff (`cm`) | Split |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NI_fengal_20241130_puducherry` | `2024-11-28T12Z` | `puducherry_tn_ind` | `33,438 / 3,956` | 992.7 | 22.19 | 0.276 | 0.0000 | `train` |
| `NI_hamoon_20231024_chittagong` | `2023-10-22T12Z` | `chittagong_coxs_bgd` | `26,325 / 13,851` | 1001.4 | 17.61 | 0.383 | 0.0000 | `train` |
| `NI_michaung_20231204_andhra` | `2023-12-03T00Z` | `nellore_ap_ind` | `25,480 / 3,763` | 988.8 | 25.36 | 0.563 | 0.0000 | `train` |
| `NI_midhili_20231117_barisal` | `2023-11-15T00Z` | `barisal_meghna_bgd` | `36,012 / 16,614` | 1004.5 | 19.85 | 0.363 | 0.0000 | `val` |
| `NI_mocha_20230514_rakhine` | `2023-05-12T00Z` | `sittwe_rakhine_mmr` | `36,169 / 11,797` | **939.7** | **54.54** | **2.551** | 0.0000 | `test` |

*Canonical split (`has_storm_leakage = False`): `3` train / `1` val / `1` untouched independent test storm. Note that `NI_mocha_2023` is a Category-5 **out-of-distribution (OOD)** stress test (~`4.5×` larger non-tidal surge residual `SWL` and `2.15×` stronger winds than the training set maximum).*

---

### 6.4 Phase 4 — Controlled `2 × 2` Native 19-Channel GPU Ablation (`Physics Loss × Pushforward Curriculum`)

All 4 arms (`results/phase3_phase4_20261219T093000Z/`) trained **from scratch** (`--no-warm-start`, native `19ch`, `7,093,315` params, `0` zero-padded weights, `seed = 42`, `15` epochs, `batch_size = 2`, `AdamW 2e-4 → 2e-5`, `mode = 'direct'`, `75` train / `25` val 12h windows starting at `t >= 36`):

- Best Val 12h Loss: **`A_data_no_rollout`** `0.000394` | **`B_pinn_no_rollout`** `0.000389` | **`C_data_pushforward`** `0.001063` | **`D_pinn_pushforward`** `0.001322`.

#### Table 6.4a — Horizon CWL / Surge-Residual RMSE (`cm`, `13` complete 24h windows per split)

| Split | Lead | `A` (Data, k=0) | `B` (PINN, k=0) | `C` (Data, PF) | `D` (PINN, PF) | Persistence | Causal Harmonic |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val`** (`Midhili`) | **+1h** | 31.93 | 32.09 | **29.45** | 31.43 | 34.42 | 7.66 |
| **`val`** (`Midhili`) | **+6h** | 124.09 | 124.64 | **109.08** | 113.97 | 126.86 | 10.44 |
| **`val`** (`Midhili`) | **+12h** | 20.29 | 22.85 | 33.22 | **19.08** | 31.70 | 10.34 |
| **`val`** (`Midhili`) | **+24h** | **24.14** | 25.19 | 43.76 | 41.35 | 24.45 | 9.86 |
| **`test`** (`Mocha`, OOD) | **+1h** | 12.26 | 12.05 | 15.34 | **11.30** | 16.34 | 7.98 |
| **`test`** (`Mocha`, OOD) | **+6h** | 47.12 | 46.97 | 51.35 | **45.02** | 60.58 | 21.29 |
| **`test`** (`Mocha`, OOD) | **+12h** | **23.56** | 29.77 | 31.45 | 44.06 | 31.32 | 21.43 |
| **`test`** (`Mocha`, OOD) | **+24h** | 58.57 | 55.39 | **47.96** | 79.84 | 37.33 | 24.67 |

*(Bold marks the best neural arm per row. All `CWL` and `SWL` surge-residual RMSE values match in the Phase 3/4 report because each arm's `val`/`test` table reports identical paired residual errors.)*

#### Table 6.4b — Pooled (`+1..+24h`) Nearshore, Peak/Timing & Decomposed PDE Residuals

| Split | Method | All-Ocean RMSE (`cm`) | Nearshore `<40 m` (`cm`) | Nearshore `<10 m` (`cm`) | Pixel Peak MAE (`cm`) | Peak Timing MAE (`hr`) | Mass MSE | Mom-X / Mom-Y MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val`** | `A_data_no_rollout` | 81.02 | 90.33 | 89.74 | 83.79 | **4.72** | 2.07e-10 | 4.13e-10 / 2.58e-10 |
| **`val`** | `B_pinn_no_rollout` | 81.39 | 90.27 | 89.52 | 85.21 | 5.66 | **1.98e-10** | 4.06e-10 / 2.54e-10 |
| **`val`** | `C_data_pushforward` | **70.80** | **81.49** | **81.79** | **77.81** | 7.37 | 3.21e-10 | **2.79e-10 / 1.71e-10** |
| **`val`** | `D_pinn_pushforward` | 75.65 | 85.17 | 84.58 | 91.70 | 7.68 | 5.94e-10 | 3.77e-10 / 2.16e-10 |
| **`val`** | `Persistence` / `Harmonic` | 87.90 / 10.31 | 94.76 / 14.10 | 92.06 / 15.02 | — / 6.64 | — / 0.38 | — | — |
| **`test`** | `A_data_no_rollout` | 46.38 | 49.35 | 51.53 | **44.15** | 2.93 | 2.92e-10 | 1.02e-10 / 7.28e-11 |
| **`test`** | `B_pinn_no_rollout` | 47.93 | 49.91 | 51.65 | 51.99 | **2.87** | 2.59e-10 | 8.78e-11 / 6.29e-11 |
| **`test`** | `C_data_pushforward` | **44.75** | **48.66** | **49.77** | 56.69 | 7.69 | 3.75e-10 | 7.08e-11 / 5.60e-11 |
| **`test`** | `D_pinn_pushforward` | 55.81 | 53.45 | 54.34 | 59.03 | 11.42 | **2.08e-10** | **6.89e-11 / 4.85e-11** |
| **`test`** | `Persistence` / `Harmonic` | 53.26 / 22.34 | 59.66 / 23.27 | 61.94 / 25.76 | — / 23.64 | — / 1.51 | — | — |

#### Table 6.4c — Initial-State Sensitivity (`Mocha`, `start_t = 40`, 5 seeds) & RTX 4050 Runtime (`288` substeps)

| Arm | `+24h` ΔRMSE (`5 cm` SD) | `+24h` ΔRMSE (`10 cm` SD) | Median Latency (`s`) | p95 Latency (`s`) | Peak VRAM (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A_data_no_rollout` | +0.38 ± 0.02 cm | +1.31 ± 0.05 cm | 3.2493 | 3.2622 | 1340.33 |
| `B_pinn_no_rollout` | +0.31 ± 0.03 cm | +1.16 ± 0.05 cm | **3.2083** | 3.2491 | 1340.40 |
| `C_data_pushforward` | +0.34 ± 0.01 cm | +1.29 ± 0.03 cm | 3.2219 | **3.2393** | 1340.33 |
| `D_pinn_pushforward` | **-0.08 ± 0.03 cm** | **-0.01 ± 0.05 cm** | 3.2532 *(n=20)* | 3.3215 | 1340.40 |

#### Key Scientific Findings, Negative Results & Next Direction
- **Positive Results:**
  - `C_data_pushforward` achieved the lowest pooled `+1..+24h` neural RMSE across **both** `val` (`70.80 cm` vs Persistence `87.90 cm`) and OOD `test` (`44.75 cm` vs Persistence `53.26 cm`; nearshore `<40 m`: `48.66` vs `59.66 cm`), and cut `+24h` OOD error from `58.57 cm` (`A`) down to `47.96 cm`.
  - `D_pinn_pushforward` achieved the best short-lead OOD `test` accuracy (`11.30 cm` at `+1h`, `45.02 cm` at `+6h`), best `val` `+12h` RMSE (`19.08 cm`), lowest OOD Mass & Momentum PDE residuals, and near-zero `+24h` initial-state noise amplification (`-0.08 / -0.01 cm`).
  - Full 24-hour (`288` micro-step) inference runs reliably in `3.21–3.25 s` median (`1340.4 MiB` VRAM) on consumer laptop hardware.
- **Honest Negative / Mixed Results & Methodological Caveats:**
  - **Causal Harmonic OLS beats all direct total-elevation neural arms at `+24h`** (`9.86 cm` on tide-dominated `val` vs `24.14 cm` best neural `A`; `24.67 cm` on OOD `test` vs `47.96 cm` best neural `C` and `79.84 cm` `D`, where OOD wind/pressure induces `-64.89 cm` bias in `D`).
  - **Small storm count & extreme OOD test shift:** `3` train / `1` val / `1` test storms (`13` overlapping windows per storm) in the Bay of Bengal (`NI`) only; `Mocha` (`2.551 m` SWL, `54.54 m/s` wind) is far outside the training envelope (`<= 0.563 m` SWL, `<= 25.36 m/s`).
  - **Model-world reference:** Evaluated against operational `STOFS-2D-Global` ADCIRC + `GFS 0.25°` forecasts, not sparse tide-gauge observations.
- **Concrete Next Step:** Train in **causal harmonic residual mode (`--mode residual`)**—already implemented and smoke-tested across CPU/CUDA (`storm_experiments.py`, `smoke_modes.py`)—on an expanded multi-Category, multi-basin storm corpus so deterministic harmonic regression removes astronomical tides while the 19-channel Spherical PINN dedicates full capacity to the non-linear storm-surge residual.

---

## 7. Setup, Reproducible Experiments & Operational Forecast CLI

### 7.1 Environment Setup
```bash
python3 -m venv venv
./venv/bin/pip install -r ai_engine/requirements.txt

# Optional: authenticate Google Earth Engine & Hugging Face CLI
./venv/bin/earthengine authenticate
hf auth login
```

### 7.2 Reproduce Phase 3 BoB Ingestion & Phase 4 `2 × 2` GPU Ablations
```bash
export MPLCONFIGDIR=/tmp/stormplot PYTHONDONTWRITEBYTECODE=1
./venv/bin/python ai_engine/ingestion/bob_cyclone_ingest.py build-grids --raw-dir ai_engine/data/bob_cyclone_raw --out-dir ai_engine/data/bob_cyclone_tensors
./venv/bin/python ai_engine/phase3_phase4_runner.py --tensor-dir ai_engine/data/bob_cyclone_tensors --ckpt-root ai_engine/checkpoints/phase3_phase4_20261219T093000Z
./venv/bin/python ai_engine/phase3_phase4_eval.py --ckpt-root ai_engine/checkpoints/phase3_phase4_20261219T093000Z --tensor-dir ai_engine/data/bob_cyclone_tensors --output-dir results/phase3_phase4_20261219T093000Z
```

### 7.3 Reproduce Phases 0–2 Benchmarks, Audits & Controlled Experiment Preflights
```bash
# Verify SHA-256 checksums & offline Odisha paired audit
sha256sum --check --quiet results/continuation_20261216T0943Z/SHA256SUMS
./venv/bin/python ai_engine/audit_saved_rows.py results/phase1_phase2_20261216T072000Z results/continuation_20261216T0943Z

# Phase 1 (162 windows + causal harmonic) & Phase 2 audit
./venv/bin/python ai_engine/eval_rollout.py --benchmark --all-windows --phase2-audit --split in-sample-exploratory --allow-adapted-14to19 --checkpoint ai_engine/checkpoints/surge_unet_weights_epoch_10.pt --harmonic-min-history-hrs 36.0 --seed 42 --hours 24 --output-dir results/phase1_phase2_repro

# Dry-run 8-arm direct/residual x physics x pushforward preflight check
./venv/bin/python ai_engine/storm_experiments.py --tensor-dir ai_engine/data/bob_cyclone_tensors --output /tmp/storm_matrix_preflight
```

### 7.4 Global Multi-Basin ETL & Training
```bash
# 1. Inspect the 52-event 6-basin global catalog (or add --sync-ibtracs to refresh from NOAA IBTrACS)
./venv/bin/python ai_engine/ingestion/global_catalog.py

# 2. Extract interleaved multi-basin unstructured surge + velocity slices from NOAA STOFS-2D-Global S3
./venv/bin/python ai_engine/ingestion/batch_orchestrator.py 24

# 3. Fetch global Copernicus GLO-30 + ETOPO1 patch meshes & ERA5 wind + MSLP cubes (auto-falls back to ERDDAP/Open-Meteo)
./venv/bin/python ai_engine/ingestion/gee_ingestion.py

# 4. Build 7-variable 256x256 structured training tensors (causal Poisson + Coriolis Ekman fallback if vel absent)
./venv/bin/python ai_engine/processing/mesh_interpolator.py --overwrite

# 5. Train the 19-channel Global Spherical PINN (direct or causal-harmonic residual mode)
./venv/bin/python ai_engine/train.py --epochs 15 --batch-size 2 --mode direct
./venv/bin/python ai_engine/train.py --epochs 15 --batch-size 2 --mode residual --no-warm-start --require-strict-cyclone-data

# 6. Sync dataset & best global checkpoint to private Hugging Face Dataset repo
./venv/bin/python ai_engine/ingestion/hf_archive.py push --checkpoints
```

### 7.5 Live Operational & Historical Global Forecasting (`predict_global.py`)
```bash
# List all active hurricanes, typhoons, and cyclones on Earth right now
./venv/bin/python ai_engine/predict_global.py --list-active

# Forecast an active cyclone (or any historical 6-basin catalog storm) by name
./venv/bin/python ai_engine/predict_global.py --storm Milton --hours 24

# Live GFS + STOFS forecast for ANY coastal coordinate worldwide (e.g., Kagoshima Bay, Japan)
./venv/bin/python ai_engine/predict_global.py --lat 31.5 --lon 130.6 --patch-id kagoshima_jpn --hours 36

# Historical replay at any global coordinate & date (e.g., Cyclone Freddy in Mozambique, Southern Hemisphere)
./venv/bin/python ai_engine/predict_global.py --lat -18.0 --lon 36.9 --date 2023-03-11 --hours 24

# Offline / "What-If" Category-4 Holland Cyclone scenario across the +/-180 deg Pacific Date Line (Fiji)
./venv/bin/python ai_engine/predict_global.py --lat -17.8 --lon 179.2 --patch-id fiji_dateline --hours 24 --synthetic-vmax 58 --allow-synthetic-topo

# Forecast driven by a local WMO GRIB2 / NetCDF meteorological file
./venv/bin/python ai_engine/predict_global.py --lat 20.0 --lon 86.0 --grib path/to/gfs_forecast.grib2 --hours 48
```

### 7.6 Verification Suite & Synthetic Mode Smoke Tests (`35` Unit Tests)
```bash
./venv/bin/python -m unittest discover -s ai_engine/tests -v
./venv/bin/python ai_engine/models/surge_unet.py
CUDA_VISIBLE_DEVICES="" ./venv/bin/python ai_engine/tests/smoke_modes.py cpu /tmp/smoke_cpu.json
./venv/bin/python ai_engine/tests/smoke_modes.py cuda /tmp/smoke_cuda.json
```
