# Global Relocatable Cyclone Storm-Surge Forecaster (Spherical PINN)

A **Global Physics-Informed Neural Network (PINN) Hydrodynamic Surrogate** that predicts 2D coastal storm-surge water elevation & depth-averaged ocean currents $(\zeta, u, v)$ for **any tropical or extratropical cyclone on Earth** at ~1.7 km coastal resolution—running a 24-to-72-hr rollout in secs within **1.23 GB VRAM** on a single consumer laptop GPU.

---

## Table of Contents
1. [The Aim: Why This Exists & Why a Relocatable Patch?](#1-the-aim-why-this-exists--why-a-relocatable-patch)
2. [End-to-End Architecture & Dataflow](#2-end-to-end-architecture--dataflow)
3. [Repository Map & Code Reading Order](#3-repository-map--code-reading-order)
4. [Master Dictionary of Constants, Variables & All 19 Neural Channels](#4-master-dictionary-of-constants-variables--all-19-neural-channels)
5. [Complete Mathematical Formulations & Exact Code Bridges](#5-complete-mathematical-formulations--exact-code-bridges)
   - [5.1 Spherical Geometry, Antimeridian Wrapping & Coriolis (`config.py`)](#51-spherical-geometry-antimeridian-wrapping--coriolis-configpy)
   - [5.2 Delaunay Mesh Projection & Coastline-Agnostic Poisson + Ekman Currents (`mesh_interpolator.py`)](#52-delaunay-mesh-projection--coastline-agnostic-poisson--ekman-currents-mesh_interpolatorpy)
   - [5.3 Longitudinally Phased Equilibrium Tides & $SO(2)$ Weight Rotation (`surge_dataset.py`, `surge_unet.py`)](#53-longitudinally-phased-equilibrium-tides--so2-weight-rotation-surge_datasetpy-surge_unetpy)
   - [5.4 Recurrent ConvLSTM U-Net & CFL-Bounded Micro-Stepping (`surge_unet.py`)](#54-recurrent-convlstm-u-net--cfl-bounded-micro-stepping-surge_unetpy)
   - [5.5 Pushforward Curriculum & Spherical Shallow-Water PINN Loss (`train.py`)](#55-pushforward-curriculum--spherical-shallow-water-pinn-loss-trainpy)
   - [5.6 Live Global Forecasting & Holland (1980) Parametric Cyclone Vortex (`live_forecast.py`, `predict_global.py`)](#56-live-global-forecasting--holland-1980-parametric-cyclone-vortex-live_forecastpy-predict_globalpy)
6. [Setup, Global Multi-Basin Training & Live Forecast CLI](#6-setup-global-multi-basin-training--live-forecast-cli)

---

## 1. The Aim: Why This Exists & Why A Relocatable Patch?

### The Physical Problem
In landfalling hurricanes, typhoons & cyclones, **coastal storm surge**—not wind—is historically the primary cause of catastrophic loss of life & coastal destruction. Storm surge arises from 4 coupled mechanisms:
1. **Wind Stress Setup**: Cyclonic surface winds pile water onto shallow continental shelves & funnel it into concave bays & estuaries (scaling inversely with water depth $H$).
2. **Inverted-Barometer Suction**: Intense low atmospheric pressure in the cyclone eye sucks the sea surface upward (~$1\text{ cm}$ of sea-surface dome for every $1\text{ hPa} = 100\text{ Pa}$ drop below $1013.25\text{ hPa}$—up to $>1\text{ m}$ in Category 5 super-typhoons).
3. **Coriolis / Ekman Deflection**: Planetary rotation deflects wind-driven transport **to the right** in the Northern Hemisphere ($f > 0$) and **to the left** in the Southern Hemisphere ($f < 0$), trapping coastal Kelvin/shelf waves along landfall coastlines.
4. **Non-Linear Astronomical Tide Interaction**: Storm surge interacts non-linearly with local semi-diurnal and diurnal lunar/solar tides via total depth $H = \zeta - z_{\text{topo}}$ and quadratic bottom friction.

### Why a Relocatable $4^\circ \times 4^\circ$ ($256 \times 256$) Spherical Patch?
Operational numerical storm-surge solvers like **NOAA STOFS-2D-Global (ADCIRC)** integrate the Shallow-Water Equations across ~15 million unstructured finite-element nodes on HPC supercomputers. Conversely, a uniform global Cartesian grid at coastal-resolving `1.74 km` spacing would require `~23,000 × 11,500` pixels per micro-step—exceeding multi-GPU cluster memory.

Instead, this engine implements a **Movable Spherical Lens (`DomainPatch`)**:
- Fixes a sharp **`256 × 256` grid spanning `4.0° × 4.0°`** (~`445 km × 445 km`, resolving shelves, bays, straits, and barrier islands at ~`1.74 km` pixel pitch).
- **Relocates anywhere on Earth** across all **6 WMO Tropical Cyclone Basins** (North Atlantic, Eastern/Western North Pacific, North/South Indian, South Pacific/Australia).
- Explicitly feeds **local spherical geometry, planetary spin ($f$), air-pressure deficit, and longitude-phased tidal potentials** into both the neural network and the governing PDE loss so a single lightweight model (`~1.23 GB` training VRAM) generalizes across hemispheres, latitudes, tidal regimes, and the $\pm 180^\circ$ Pacific Date Line.

---

## 2. End-to-End Architecture & Dataflow

```mermaid
flowchart TD
    subgraph ETL["A. Multi-Basin Historical Training ETL"]
        CAT["global_catalog.py (48 Seed Events across 6 WMO Basins + IBTrACS Sync)"] --> S3["batch_orchestrator.py (NOAA STOFS-2D-Global S3 Unstructured ADCIRC)"]
        CAT --> GEE["gee_ingestion.py (Copernicus GLO-30 DEM + ETOPO1 + ERA5 Wind & MSLP)"]
        GEE --> FALL["Zero-Auth Fallbacks (NOAA ERDDAP ETOPO 2022 + Open-Meteo ERA5)"]
        S3 --> INTERP["mesh_interpolator.py (Delaunay Regrid + 2D Poisson & Coriolis Ekman Solver)"]
        GEE --> INTERP
        FALL --> INTERP
        INTERP --> TENS["structured_surge_{event_id}.nc (7 Vars: topo, surge_h/u/v, wind_u/v, msl)"]
        TENS <--> HF["hf_archive.py (Private Hugging Face Dataset Sync & Manifest)"]
    end

    subgraph CORE["B. 19-Channel Global Spherical PINN"]
        TENS --> DS["surge_dataset.py (16 Forcing Ch + 5-min Substep Interpolation)"]
        DS --> UNET["surge_unet.py (Checkpointed GroupNorm U-Net + ConvLSTM Bottleneck)"]
        UNET --> PINN["train.py (Pushforward Curriculum + Spherical Shallow-Water PDE Loss)"]
    end

    subgraph OPS["C. Live Operational Global Forecasting"]
        ACT["live_forecast.py (NHC + IBTrACS-ACTIVE + GDACS Live Cyclones)"] --> CLI["predict_global.py (--list-active | --storm | --lat/--lon)"]
        GFS["Live Open-Meteo GFS 0.25 / Custom GRIB2 / Holland Vortex"] --> CLI
        INIT["Live STOFS-2D-Global S3 Nowcast / Inverted-Barometer Equilibrium"] --> CLI
        PINN -->|"global_surge_unet_best.pt"| CLI
        CLI --> OUT["Geo-Referenced Forecast NetCDF + 4-Horizon Diagnostic Maps"]
    end
```

---

## 3. Repository Map & Code Reading Order

Read the codebase in this exact sequence—each module builds directly on the concepts defined in the previous one:

| Order | File | Core Responsibility |
| :---: | :--- | :--- |
| **1** | `ai_engine/config.py` | Planetary constants, normalization scales, neural channel counts, and `DomainPatch` (spherical metrics, Coriolis, antimeridian wrapping). |
| **2** | `ai_engine/ingestion/global_catalog.py` | 48-event 6-basin seed catalog (`StormEvent`), live NOAA IBTrACS CSV sync, and hemisphere-stratified train/validation splitting. |
| **3** | `ai_engine/ingestion/batch_orchestrator.py` | Multi-process HTTP range-request slicer extracting regional unstructured `zeta`, `u-vel`, `v-vel` from `s3://noaa-gestofs-pds`. |
| **4** | `ai_engine/ingestion/gee_ingestion.py` | Per-patch static topography (`Copernicus GLO-30` + `ETOPO1` or `ERDDAP ETOPO 2022`) and dynamic hourly `wind_u, wind_v, msl` (`GEE ERA5` or `Open-Meteo`). |
| **5** | `ai_engine/ingestion/hf_archive.py` | Builds `manifest.json` (basin/hemisphere catalog) and syncs tensors & checkpoints with a private Hugging Face Dataset repo. |
| **6** | `ai_engine/processing/mesh_builder.py` | Standalone GeoTIFF CRS alignment, bilinear resampling, and land-over-ocean raster fusion (`MeshBuilder`). |
| **7** | `ai_engine/processing/mesh_interpolator.py` | Projects unstructured ADCIRC meshes onto `256 × 256` grids and solves the coastline-agnostic 2D Poisson + Coriolis Ekman velocity equations. |
| **8** | `ai_engine/processing/assimilation_pipeline.py` | Decodes raw WMO `GRIB2` / `NetCDF` forecasts (`cfgrib`/`eccodes`), computes hurricane-capped wind stress, and regrids `[0, 360]` grids onto any `DomainPatch`. |
| **9** | `ai_engine/models/surge_dataset.py` | `HydroDataset` (LRU-cached 12h windows) and `build_forcing_seq` (constructs 5-min sub-stepped 16-channel global forcing sequences). |
| **10** | `ai_engine/models/surge_unet.py` | `RecurrentSurgeUNet` (`19 → 3` channels, `GroupNorm`, `ConvLSTMCell`, activation checkpointing) and $SO(2)$-rotated `14 → 19` checkpoint loader. |
| **11** | `ai_engine/train.py` | Zero-VRAM pushforward unrolling, `bfloat16` mixed-precision training, and `AutoregressivePINNLoss` (spherical Shallow-Water PDEs). |
| **12** | `ai_engine/eval_rollout.py` | 24-hour autoregressive hindcast evaluator computing wet-ocean RMSE/MAE (cm) across stratified multi-basin holdout storms. |
| **13** | `ai_engine/ingestion/live_forecast.py` | Multi-agency active global cyclone tracker, live GFS `0.25°` fetcher, STOFS S3 ocean initializer, and parametric Holland (1980) vortex generator. |
| **14** | `ai_engine/predict_global.py` | End-to-end operational CLI (`--list-active`, `--storm`, `--lat/--lon`, `--date`, `--grib`, `--synthetic-vmax`). |
| **15** | `ai_engine/tests/test_global_pipeline.py` | Automated physics & geometry unit test suite (antimeridian wrapping, 4-coast Poisson symmetry, NH/SH Ekman mirror flip, tidal invariance). |

---

## 4. Master Dictionary of Constants, Variables & All 19 Neural Channels

### 4.1 Planetary & Fluid Constants (`config.py`, `train.py`)

| Code Identifier | Math Symbol | Value & Units | Physical Origin & Role |
| :--- | :---: | :--- | :--- |
| `R_EARTH_M` | $R$ | $6{,}371{,}000.0\text{ m}$ | Mean spherical radius of Earth; converts angular $(\Delta\phi, \Delta\lambda)$ to meters $(\Delta y, \Delta x)$. |
| `OMEGA_EARTH` | $\Omega$ | $7.2921159 \times 10^{-5}\text{ rad s}^{-1}$ | Earth's sidereal rotation rate $\frac{2\pi}{86{,}164.09\text{ s}}$; drives Coriolis vorticity $f = 2\Omega\sin\phi$. |
| `STD_ATM_PA` | $P_{\text{std}}$ | $101{,}325.0\text{ Pa}$ | Standard sea-level atmospheric pressure ($1013.25\text{ hPa}$); zero-deficit baseline for inverted-barometer suction. |
| `GRAVITY` | $g$ | $9.81\text{ m s}^{-2}$ | Gravitational acceleration driving barotropic free-surface wave speed $c = \sqrt{gH}$ and slope restoring force $-g\nabla\zeta$. |
| `RHO_AIR` | $\rho_a$ | $1.225\text{ kg m}^{-3}$ | Standard marine surface air density in wind shear stress $\boldsymbol{\tau}_w = \rho_a C_d |\mathbf{W}|\mathbf{W}$. |
| `RHO_WATER` | $\rho_w$ | $1025.0\text{ kg m}^{-3}$ | Seawater density (~35 ppt salinity); scales wind acceleration $\frac{\boldsymbol{\tau}_w}{\rho_w H}$ and pressure gradient $-\frac{\nabla P}{\rho_w}$. |
| `manning_n` | $n$ | $0.02\text{ s m}^{-1/3}$ | Manning seabed roughness coefficient in quadratic bottom friction $\frac{g n^2 \mathbf{u}|\mathbf{u}|}{H^{4/3}}$. |
| `dry_tolerance` | $H_{\text{dry}}$ | $0.05\text{ m}$ | $5\text{ cm}$ total water column threshold separating active wet cells ($H > H_{\text{dry}}$) from dry land in PDE masking. |
| `J2000_EPOCH` | $t_{\text{J2000}}$ | `2000-01-01T00:00:00Z` | Fixed astronomical UTC reference epoch so tidal phase $\frac{2\pi t}{P_k}$ stays coherent across all years without `float64` precision loss. |

### 4.2 Normalization Scales & Grid Hyperparameters (`config.py`)

| Code Identifier | Math Symbol | Value | Physical Justification |
| :--- | :---: | :--- | :--- |
| `GRID_RES` | $N_y, N_x$ | $256$ | Spatial tensor height & width ($256 \times 256 = 65{,}536$ cells; divisible by $2^3 = 8$ for 3 U-Net pooling stages). |
| `DEFAULT_SPAN_DEG` | $\Delta\Phi, \Delta\Lambda$ | $4.0^\circ$ | Angular patch width & height ($\approx 445\text{ km}$ N–S, giving $\Delta y \approx 1744\text{ m}$). |
| `sub_steps_per_hour` | $N_{\text{sub}}$ | $12$ | Micro-steps per 1-hour meteorological frame ($\Delta t = \frac{3600}{12} = 300\text{ s} = 5\text{ min}$). |
| `MAX_TOPO` | $Z_{\max}$ | $8000.0\text{ m}$ | Normalizes deep subduction trenches ($-8000\text{ m}$) and coastal relief into $[-1, 1]$. |
| `MAX_WIND` | $W_{\max}$ | $85.0\text{ m s}^{-1}$ | Normalizes Category 5 super-typhoon / hurricane 10m winds ($\approx 165\text{ kt} / 306\text{ km h}^{-1}$). |
| `MAX_PRESSURE_DEFICIT` | $\Delta P_{\max}$ | $12{,}000.0\text{ Pa}$ | Normalizes central eye pressure drops up to $120\text{ hPa}$ (down to $893\text{ hPa}$). |
| `MAX_SURGE` | $\zeta_{\max}$ | $12.0\text{ m}$ | Normalizes extreme global storm tide + astronomical spring tide peaks. |
| `MAX_VEL` | $U_{\max}$ | $5.0\text{ m s}^{-1}$ | Normalizes extreme barotropic coastal jet and inlet currents. |

### 4.3 Structured NetCDF Dataset Schema (`structured_surge_{event_id}.nc`)

Every processed training cube and forecast file stores 7 float32 data variables over coordinates `(time: T, y: 256, x: 256)`:
- `topo(y, x)` $[\text{m}]$: Unified elevation $z_b$ (**negative** below sea level, e.g. $-2000\text{ m}$ ocean floor; **positive** on dry land, e.g. $+15\text{ m}$). Thus resting water depth is $H_0 = -z_b$ and total water depth is $H = \zeta - z_b$.
- `surge_h(time, y, x)` $[\text{m}]$: Free-surface water elevation $\zeta$ relative to Mean Sea Level (tide + storm surge combined).
- `surge_u(time, y, x)` $[\text{m s}^{-1}]$: Zonal (eastward) depth-averaged barotropic water velocity $u$.
- `surge_v(time, y, x)` $[\text{m s}^{-1}]$: Meridional (northward) depth-averaged barotropic water velocity $v$.
- `wind_u(time, y, x)` $[\text{m s}^{-1}]$: Zonal (eastward-blowing) 10-meter wind component $W_x$.
- `wind_v(time, y, x)` $[\text{m s}^{-1}]$: Meridional (northward-blowing) 10-meter wind component $W_y$.
- `msl(time, y, x)` $[\text{Pa}]$: Mean Sea-Level Atmospheric Pressure $P_{\text{atm}}$.

### 4.4 Complete 19-Channel Neural Input Tensor `x_t` (`(Batch, 19, 256, 256)`)

At every 5-minute micro-step, `RecurrentSurgeUNet.single_step_forward` concatenates `curr_forces` (`16` channels) and `curr_fluid` (`3` channels):

| Ch Index | Tensor Slice | Formula | Typical Range | Physical Meaning supplied to `Conv2d` & `PINNLoss` |
| :---: | :--- | :---: | :---: | :--- |
| **0** | `curr_forces[:, 0]` | $z_b / Z_{\max}$ | $[-1.0, +0.5]$ | Normalized bathymetry/topography (`< 0` defines wet ocean mask). |
| **1** | `curr_forces[:, 1]` | $W_x(t) / W_{\max}$ | $[-1.0, +1.0]$ | Linearly sub-stepped 10m eastward wind forcing. |
| **2** | `curr_forces[:, 2]` | $W_y(t) / W_{\max}$ | $[-1.0, +1.0]$ | Linearly sub-stepped 10m northward wind forcing. |
| **3** | `curr_forces[:, 3]` | $(P_{\text{std}} - P_{\text{atm}}(t)) / \Delta P_{\max}$ | $[-0.2, +1.0]$ | Atmospheric pressure deficit $\Delta P_{\text{def}}$ (eye suction dome). |
| **4** | `curr_forces[:, 4]` | $\sin\phi$ | $[-1.0, +1.0]$ | Exact normalized Coriolis parameter $\frac{f}{2\Omega}$ (`>0` NH, `<0` SH). |
| **5** | `curr_forces[:, 5]` | $\cos\phi$ | $[0.10, +1.0]$ | Spherical zonal pixel compression ratio $\frac{\Delta x(\phi)}{\Delta x_{\text{eq}}}$. |
| **6** | `curr_forces[:, 6]` | $\sin\lambda$ | $[-1.0, +1.0]$ | Antimeridian-smooth global longitude coordinate (sine). |
| **7** | `curr_forces[:, 7]` | $\cos\lambda$ | $[-1.0, +1.0]$ | Antimeridian-smooth global longitude coordinate (cosine). |
| **8, 9** | `curr_forces[:, 8:10]` | $\sin\theta_{M_2}, \cos\theta_{M_2}$ | $[-1.0, +1.0]$ | Principal lunar semi-diurnal tide ($P = 12.4206\text{ h}, m = 2$). |
| **10, 11** | `curr_forces[:, 10:12]` | $\sin\theta_{S_2}, \cos\theta_{S_2}$ | $[-1.0, +1.0]$ | Principal solar semi-diurnal tide ($P = 12.0000\text{ h}, m = 2$). |
| **12, 13** | `curr_forces[:, 12:14]` | $\sin\theta_{K_1}, \cos\theta_{K_1}$ | $[-1.0, +1.0]$ | Lunisolar declinational diurnal tide ($P = 23.9345\text{ h}, m = 1$). |
| **14, 15** | `curr_forces[:, 14:16]` | $\sin\theta_{O_1}, \cos\theta_{O_1}$ | $[-1.0, +1.0]$ | Principal lunar diurnal tide ($P = 25.8193\text{ h}, m = 1$). |
| **16** | `curr_fluid[:, 0]` | $\zeta_t / \zeta_{\max}$ | $[-1.0, +1.0]$ | Previous micro-step sea-surface elevation state. |
| **17** | `curr_fluid[:, 1]` | $u_t / U_{\max}$ | $[-1.0, +1.0]$ | Previous micro-step eastward barotropic velocity state. |
| **18** | `curr_fluid[:, 2]` | $v_t / U_{\max}$ | $[-1.0, +1.0]$ | Previous micro-step northward barotropic velocity state. |

---

## 5. Complete Mathematical Formulations & Exact Code Bridges

### 5.1 Spherical Geometry, Antimeridian Wrapping & Coriolis (`config.py`)

#### 1. Rotating the Date-Line Branch Cut ($S^1$ Quotient Arithmetic)
Standard GIS maps slice the sphere along $\pm 180^\circ$, causing a discontinuous $360^\circ$ jump right through South/West Pacific cyclone zones (Fiji, Tonga, Vanuatu, New Zealand, Aleutians). Simultaneously, meteorological datasets like NOAA GFS store longitudes in $[0^\circ, 360^\circ)$, whereas ADCIRC/GIS uses $[-180^\circ, 180^\circ)$.

For any patch centered at $\lambda_0 = \text{center\_lon}$, `DomainPatch.wrap_lon` rotates the branch cut to the **antipodal meridian** $\lambda_0 \pm 180^\circ$ on the exact opposite side of Earth:

$$\lambda_{\text{local}}(\lambda) = \lambda_0 + \Big((\lambda - \lambda_0 + 180^\circ) \bmod 360^\circ - 180^\circ\Big) \in [\lambda_0 - 180^\circ, \, \lambda_0 + 180^\circ)$$

- **Code Bridge (`config.py` → `DomainPatch.wrap_lon`)**: Because Python's `%` operator performs **floored modulo** (always returning $[0, 360)$ even for negative dividends), `self.center_lon + (((arr - self.center_lon + 180.0) % 360.0) - 180.0)` maps $[-180, 180]$ and $[0, 360]$ sources identically into a strictly monotonic local window $[\lambda_0 - 2^\circ, \lambda_0 + 2^\circ]$ (e.g., $[177.2^\circ, 181.2^\circ]$ across Fiji) with zero seam artifacts.
- When querying external WGS84 servers (GEE, NOAA ERDDAP) that reject longitudes $> 180^\circ$, `DomainPatch.bbox_segments_wgs84` splits an antimeridian patch into two valid boxes $[\lambda_{\min}, 180^\circ]$ and $[-180^\circ, \lambda_{\max} - 360^\circ]$, downloads both, and stitches them after applying `wrap_lon`.

#### 2. Spherical Metric Spacings $\Delta x(\phi)$ and $\Delta y$
On a sphere of radius $R$, the infinitesimal surface line element is:

$$ds^2 = R^2 \, d\phi^2 + R^2 \cos^2\phi \, d\lambda^2$$

Discretizing a $\Delta\Phi \times \Delta\Lambda$ patch across $N \times N$ grid points ($\Delta\phi = \frac{\Delta\Phi}{N - 1} \frac{\pi}{180}$, $\Delta\lambda = \frac{\Delta\Lambda}{N - 1} \frac{\pi}{180}$):

$$\Delta y = R \, \Delta\phi \quad (\text{constant scalar } \approx 1744\text{ m}), \qquad \Delta x(\phi_i) = R \cos(\phi_i) \, \Delta\lambda \quad (\text{shrinks toward poles})$$

- **Code Bridge (`config.py` → `DomainPatch.metric_spacings_m`)**: Returns `dx_row_m` with shape `(256, 1)` and scalar `dy_m`. Clamping `center_lat` inside $[-82^\circ, +82^\circ]$ and `dx_row_m >= 200.0` prevents polar $\cos(\pm 90^\circ) = 0$ division singularities.

#### 3. Planetary Vorticity (Coriolis Parameter)
Projecting Earth's 3D angular velocity vector $\boldsymbol{\Omega}$ onto the local vertical normal $\hat{\mathbf{k}}$ at latitude $\phi$ gives $\boldsymbol{\Omega} \cdot \hat{\mathbf{k}} = \Omega\sin\phi$, so horizontal momentum deflection $-2\boldsymbol{\Omega} \times \mathbf{u}$ is governed by:

$$f(\phi_i) = 2\Omega \sin(\phi_i)$$

- **Code Bridge (`config.py` → `DomainPatch.coriolis_f`)**: Stored as shape `(256, 1)`, automatically positive in the Northern Hemisphere, zero at the Equator, and negative in the Southern Hemisphere.

---

### 5.2 Delaunay Mesh Projection & Coastline-Agnostic Poisson + Ekman Currents (`mesh_interpolator.py`)

#### 1. Vectorized Barycentric Delaunay Regridding
Unstructured ADCIRC files (`unstructured_surge_{event_id}.nc`) provide scattered 1D node coordinates $\{(x_m, y_m)\}_{m=1}^M$ and time series $\zeta(t, m)$. `TensorInterpolator.interpolate_file` constructs the 2D Delaunay triangulation $\mathcal{T}$ once over $(x_m, y_m)$ and evaluates barycentric linear weights across all $(3 \times T)$ variable/time slices in a single C call (`scipy.interpolate.LinearNDInterpolator`). Wet ocean corner pixels lying outside the convex hull of $\mathcal{T}$ are filled via `NearestNDInterpolator` to prevent artificial $0\text{ m}$ step cliffs.

#### 2. Coastline-Agnostic 2D Elliptic Poisson Continuity Solver
When raw S3 `fields.cwl.nc` archives omit depth-averaged velocities $(u, v)$, we must reconstruct physically consistent barotropic currents for training targets **without assuming which direction the coastline faces**.

Split the depth-averaged velocity into an irrotational mass-conserving tidal/filling component $\mathbf{u}_{\text{cont}} = +\nabla\psi$ and a rotational momentum-driven component $\mathbf{u}_{\text{mom}}$. Substituting $\mathbf{u}_{\text{cont}} = \nabla\psi$ into linearized mass continuity $\frac{\partial \zeta}{\partial t} + \nabla \cdot (H_0 \mathbf{u}_{\text{cont}}) = 0$ yields the **depth-weighted 2D Poisson equation**:

$$-\nabla \cdot \big(H_0(y, x) \nabla\psi(t, y, x)\big) = \frac{\partial \zeta(t, y, x)}{\partial t} \quad \text{on } \Omega_{\text{wet}} = \{(y, x) : z_b < 0\}$$

subject to geometry-automatic boundary conditions:
- **All Coastlines & Islands ($\partial\Omega_{\text{land}}$)**: Zero normal water flux through solid land, $H_0 \frac{\partial \psi}{\partial n} = 0$ (homogeneous Neumann). In 5-point finite volume, setting the inter-cell conductance $C_{p,q} = 0$ whenever neighbor $q$ is dry **automatically enforces exact zero normal flow across North-, South-, East-, or West-facing coasts, bays, and islands**.
- **Open-Ocean Patch Borders ($\partial\Omega_{\text{open}}$)**: Where an outer border pixel of the $256 \times 256$ box is wet ocean, it connects to the global ocean reservoir $\psi_{\text{ext}} = 0$ (homogeneous Dirichlet).

- **Code Bridge (`mesh_interpolator.py` → `build_poisson_continuity_solver`)**: Because the $65{,}536 \times 65{,}536$ sparse symmetric positive-definite matrix $\mathbf{A}$ depends only on static resting depth $H_0 = \max(-z_b, 5\text{ m})$ and $(\Delta x_i, \Delta y)$, we pre-factorize $\mathbf{A}$ **once per patch** via SuperLU (`scipy.sparse.linalg.splu`) and solve $\mathbf{A}\boldsymbol{\Psi} = \frac{\partial \mathbf{Z}}{\partial t}$ for all $T = 186$ hourly steps simultaneously in `~40 ms`.

#### 3. Dual-Hemisphere $2 \times 2$ Coriolis Ekman + Barotropic Slope Balance
To capture rotational wind-driven coastal jets and geostrophic/barometric setup, we solve the quasi-steady damped linear momentum system at every wet cell:

$$\begin{bmatrix} r(H) & -f(\phi) \\ f(\phi) & r(H) \end{bmatrix} \begin{bmatrix} u_{\text{ek}} \\ v_{\text{ek}} \end{bmatrix} = \begin{bmatrix} \dfrac{\rho_a C_d |\mathbf{W}| W_x}{\rho_w H_{\text{ek}}} \\[8pt] \dfrac{\rho_a C_d |\mathbf{W}| W_y}{\rho_w H_{\text{ek}}} \end{bmatrix}, \qquad \begin{bmatrix} r_b & -f(\phi) \\ f(\phi) & r_b \end{bmatrix} \begin{bmatrix} u_{\text{baro}} \\ v_{\text{baro}} \end{bmatrix} = \begin{bmatrix} -g\dfrac{\partial \zeta}{\partial x} - \dfrac{1}{\rho_w}\dfrac{\partial P_{\text{atm}}}{\partial x} \\[8pt] -g\dfrac{\partial \zeta}{\partial y} - \dfrac{1}{\rho_w}\dfrac{\partial P_{\text{atm}}}{\partial y} \end{bmatrix}$$

Inverting the $2 \times 2$ matrix analytically with determinant $\Delta = r^2 + f^2$:

$$u = \frac{r F_x + f F_y}{r^2 + f^2}, \qquad v = \frac{r F_y - f F_x}{r^2 + f^2}$$

- **Physical Verification**: Under a pure northward wind ($F_x = 0, F_y > 0$), $u = \frac{f F_y}{r^2 + f^2}$ is **positive (eastward / rightward)** when $f > 0$ (Northern Hemisphere) and **negative (westward / leftward)** when $f < 0$ (Southern Hemisphere), with depth-varying Manning damping $r(H) = 8 \times 10^{-5} + \frac{g n^2 (0.5)}{H^{4/3}}$ over surface mixed-layer depth $H_{\text{ek}} = \text{clip}(H, 5\text{ m}, 50\text{ m})$.

---

### 5.3 Longitudinally Phased Equilibrium Tides & $SO(2)$ Weight Rotation (`surge_dataset.py`, `surge_unet.py`)

#### 1. Global Equilibrium Tidal Phase
In Laplace's tidal equations, the gravitational tidal potential of constituent $k$ propagates westward around Earth as Earth rotates eastward beneath the Moon and Sun:

$$\theta_k(t, \lambda) = \frac{2\pi \, t_{\text{J2000}}}{P_k} + m_k \lambda_{\text{rad}}$$

where $t_{\text{J2000}}$ is hours elapsed since `2000-01-01T00:00:00Z`, $\lambda_{\text{rad}} = \text{atan2}(\sin\lambda, \cos\lambda) \in [-\pi, \pi]$, and $(P_k, m_k)$ are:
- **$M_2$**: $P_1 = 12.4206012\text{ h}$, $m_1 = 2$ (semi-diurnal, 2 high tides per lunar day)
- **$S_2$**: $P_2 = 12.0000000\text{ h}$, $m_2 = 2$ (semi-diurnal, 2 high tides per solar day; beats with $M_2$ over 14.77 days for Spring/Neap tides)
- **$K_1$**: $P_3 = 23.9344696\text{ h}$, $m_3 = 1$ (diurnal, 1 sidereal day)
- **$O_1$**: $P_4 = 25.8193417\text{ h}$, $m_4 = 1$ (diurnal lunar declination inequality)

- **Why $m_k \lambda_{\text{rad}}$ is essential globally**: Shifting $15^\circ$ East ($\Delta\lambda = +\frac{\pi}{12}$) advances local solar time by $+1\text{ hour}$. For $S_2$ ($P = 12\text{ h}, m = 2$), $\frac{2\pi(t - 1)}{12} + 2\left(\frac{\pi}{12}\right) = \frac{2\pi t}{12}$, making astronomical tidal forcing **invariant to global longitude** rather than locked to a single timezone.

#### 2. Exact $SO(2)$ Phase Rotation for Legacy 14-Channel Checkpoints (`load_checkpoint_flexible`)
Legacy regional checkpoints trained at Odisha ($\lambda_0 = 86.0^\circ = 1.50098\text{ rad}$) learned first-layer convolution weights $(w_s, w_c)$ multiplying UTC-only $(\sin\omega_k t, \cos\omega_k t)$. Since $\omega_k t = \theta_k - \alpha_k$ where $\alpha_k = m_k \lambda_0$, trigonometric expansion gives:

$$w_s \sin(\theta_k - \alpha_k) + w_c \cos(\theta_k - \alpha_k) = \underbrace{(w_s \cos\alpha_k + w_c \sin\alpha_k)}_{w'_s}\sin\theta_k + \underbrace{(-w_s \sin\alpha_k + w_c \cos\alpha_k)}_{w'_c}\cos\theta_k$$

Applying this orthogonal $SO(2)$ rotation matrix alongside scale-ratio rescaling ($\frac{8000}{4000}$ on bathymetry, $\frac{85}{50}$ on wind, $\frac{12}{10}$ on $\zeta$ input, $\frac{10}{12}$ on $\zeta$ output) allows legacy 14-channel weights to warm-start into the 19-channel global model with **zero phase shock** (reducing zero-shot 24h rollout RMSE from `228.6 cm` down to `27.6 cm`).

---

### 5.4 Recurrent ConvLSTM U-Net & CFL-Bounded Micro-Stepping (`surge_unet.py`)

#### 1. Spatial Encoder–Decoder + Bottleneck ConvLSTM
At each 5-minute micro-step $\tau \in \{1, \dots, 12\}$:
1. **3-Stage GroupNorm Encoder** (`256 → 128 → 64 → 32`, channels `19 → 64 → 128 → 256`): Uses `padding_mode='replicate'` (zero-gradient Neumann image border) and `GroupNorm(num_groups=8)` (completely immune to small `batch_size = 2` statistics skew and deterministic across `torch.utils.checkpoint` recomputation passes).
2. **Bottleneck `ConvLSTMCell` (`32 × 32`, `256` hidden channels)**: Maintains recurrent wave memory $(\mathbf{h}_\tau, \mathbf{c}_\tau)$ across multi-hour rollouts (e.g., shelf-wave reflection and tidal inertia):

   $$\begin{aligned}
   [\mathbf{i}_\tau, \mathbf{f}_\tau, \mathbf{o}_\tau, \mathbf{g}_\tau] &= [\sigma, \sigma, \sigma, \tanh]\big(\text{Conv}_{3\times 3}([\mathbf{p}_{3,\tau}, \, \mathbf{h}_{\tau-1}])\big) \\
   \mathbf{c}_\tau &= \mathbf{f}_\tau \odot \mathbf{c}_{\tau-1} + \mathbf{i}_\tau \odot \mathbf{g}_\tau, \qquad \mathbf{h}_\tau = \mathbf{o}_\tau \odot \tanh(\mathbf{c}_\tau)
   \end{aligned}$$

3. **Checkerboard-Free Bilinear Decoder** (`32 → 64 → 128 → 256`): Replaces `ConvTranspose2d` with `Upsample(mode='bilinear') + Conv2d(3×3)` concatenated with encoder skip connections (`d3, d2, d1`) so spatial derivatives $\frac{\partial \zeta}{\partial x}, \frac{\partial u}{\partial x}$ in the PINN loss never suffer from $2\times 2$ checkerboard grid noise.

#### 2. Residual Micro-Step Update & CFL Stability
On a continental shelf of depth $H \approx 100\text{ m}$ (or deep ocean up to $1000\text{ m}$), the barotropic gravity-wave speed is $c = \sqrt{gH} \approx 31\text{–}99\text{ m/s}$. Across a pixel of $\Delta x \approx 1740\text{ m}$, an explicit 1-hour step ($\Delta t = 3600\text{ s}$) violates the Courant–Friedrichs–Lewy (CFL) number $\text{CFL} = \frac{c \Delta t}{\Delta x} \gg 1$. Sub-stepping at **$\Delta t = 300\text{ s}$ (12 steps/hour)** keeps wave propagation local ($\sim 1\text{–}15$ pixels per micro-step, well within the U-Net's receptive field), updated via a $\tanh$-bounded residual masked strictly to wet ocean pixels $M_{\text{wet}} = \mathbb{I}(z_b < 0)$:

$$\mathbf{s}_{\tau} = \text{clamp}\Big(\mathbf{s}_{\tau-1} + 0.012 \cdot \tanh\big(\text{Conv}_{1\times 1}(\mathbf{u}_{3,\tau})\big) \odot M_{\text{wet}}, \; -1.0, \; +1.0\Big) \odot M_{\text{wet}}$$

In physical units, $0.012 \times \zeta_{\max} = 0.144\text{ m}$ max change per 5 minutes ($1.73\text{ m/hr}$ max surge rise rate), guaranteeing rollout boundedness even over 72+ hours (864 recurrent steps). Wrapping `single_step_forward` in `torch.utils.checkpoint(..., use_reentrant=False)` keeps 12-step training VRAM at **`1.23 GB`**.

---

### 5.5 Pushforward Curriculum & Spherical Shallow-Water PINN Loss (`train.py`)

#### 1. Zero-VRAM Pushforward Autoregressive Curriculum
Models trained strictly on 1-hour teacher forcing accumulate drift when unrolled for 24 hours. During epoch $e$, `train.py` unrolls $k \in [0, \min(11, 2e)]$ prior hours under `torch.no_grad()` + `bfloat16` autocast (costing **0 extra autograd VRAM**), detaches $(\mathbf{s}_k, \mathbf{h}_k, \mathbf{c}_k)$, and backpropagates full `float32` data + PDE gradients across hour $k \to k + 1$. This forces the network to learn recovery trajectories from its own multi-hour prediction distribution.

#### 2. Spherical 2D Depth-Integrated Shallow-Water PDE Residuals (`AutoregressivePINNLoss`)
Unscaling network outputs to physical SI units ($\zeta, u, v, z_b, W_x, W_y, \Delta P_{\text{def}}$), let total water depth be $H = \max(\zeta - z_b, 1.0\text{ m})$ and detached wet mask be $M_{\text{wet}} = \mathbb{I}(H_{\text{prev}} > 0.05\text{ m})$. Using batched per-sample central differences `spherical_grad_xy` with each storm's own $(\Delta x_i(\phi), \Delta y)$:

1. **Spherical Mass Conservation (Continuity with Meridian Convergence)**:
   $$R_{\text{mass}} = \frac{1}{\max(H, 5\text{ m})}\left[\frac{\zeta^\tau - \zeta^{\tau-1}}{\Delta t} + \frac{\partial (H u)}{\partial x} + \frac{1}{\cos\phi}\frac{\partial (H v \cos\phi)}{\partial y}\right]$$

2. **Spherical Zonal ($x$) & Meridional ($y$) Momentum Conservation**:
   $$\begin{aligned}
   R_{\text{mom}, x} &= \frac{1}{g}\left[\frac{u^\tau - u^{\tau-1}}{\Delta t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} + g\frac{\partial \zeta}{\partial x} - \frac{1}{\rho_w}\frac{\partial (\Delta P_{\text{def}})}{\partial x} - f(\phi) v - \frac{\rho_a C_d(|\mathbf{W}|) W_x |\mathbf{W}|}{\rho_w H + 1} + \frac{g n^2 u |\mathbf{u}|}{H^{4/3} + 10^{-4}}\right] \\[6pt]
   R_{\text{mom}, y} &= \frac{1}{g}\left[\frac{v^\tau - v^{\tau-1}}{\Delta t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + g\frac{\partial \zeta}{\partial y} - \frac{1}{\rho_w}\frac{\partial (\Delta P_{\text{def}})}{\partial y} + f(\phi) u - \frac{\rho_a C_d(|\mathbf{W}|) W_y |\mathbf{W}|}{\rho_w H + 1} + \frac{g n^2 v |\mathbf{u}|}{H^{4/3} + 10^{-4}}\right]
   \end{aligned}$$

   where hurricane-capped Large & Pond (1981) / Powell (2003) air-sea drag is:
   $$C_d(|\mathbf{W}|) = \text{clip}\big(0.00049 + 0.000065|\mathbf{W}|, \; 0.0012, \; 0.0025\big)$$
   *(Note: Since $\Delta P_{\text{def}} = P_{\text{std}} - P_{\text{atm}}$, $-\frac{1}{\rho_w}\nabla(\Delta P_{\text{def}}) = +\frac{1}{\rho_w}\nabla P_{\text{atm}}$; in static equilibrium $g\nabla\zeta = \frac{1}{\rho_w}\nabla(\Delta P_{\text{def}}) \implies \zeta = +\frac{\Delta P_{\text{def}}}{\rho_w g}$, producing the exact upward eye dome.)*

3. **Coastal-Weighted Data Loss + Total PINN Objective**:
   Shallow continental shelves and estuaries ($H_0 < 40\text{ m}$) amplify storm surge up to $5\times$ compared to the deep abyssal ocean, so `compute_data_loss` up-weights coastal pixels exponentially up to $4\times$:

   $$w_{\text{coast}}(H_0) = M_{\text{wet}}\Big(1 + 3 e^{-H_0 / 40\text{ m}}\Big)$$

   $$\mathcal{L}_{\text{data}} = \frac{\langle (\hat{\zeta} - \zeta)^2 \, w_{\text{coast}} \rangle}{\langle w_{\text{coast}} \rangle} + 0.15 \, \frac{\langle \big((\hat{u} - u)^2 + (\hat{v} - v)^2\big) M_{\text{wet}} \rangle}{\langle M_{\text{wet}} \rangle}$$

   $$\mathcal{L}_{\text{PDE}} = \langle (R_{\text{mass}} M_{\text{wet}})^2 \rangle + \langle (R_{\text{mom}, x} M_{\text{wet}})^2 \rangle + \langle (R_{\text{mom}, y} M_{\text{wet}})^2 \rangle + 0.01 \, \mathcal{L}_{\text{smooth}}, \qquad \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + 10^{-2}\overline{\mathcal{L}}_{\text{PDE}}$$

---

### 5.6 Live Global Forecasting & Holland (1980) Parametric Cyclone Vortex (`live_forecast.py`, `predict_global.py`)

At operational inference time (`predict_global.py`):
1. **Active Global Cyclone Discovery**: Queries **NOAA NHC (`CurrentStorms.json`)**, **NOAA IBTrACS-ACTIVE**, and **UN/EC GDACS Global TC GeoJSON**, deduplicating storm centers within $2.2^\circ$ across all global ocean basins.
2. **Meteorological Forcing**: Pulls live `+0h..+72h` forecasts via **Open-Meteo Global GFS `0.25°`**, historical replays via **Open-Meteo ERA5**, local **WMO GRIB2** files via `GribProcessor.regrid_to_patch`, or an analytical **Holland (1980) cyclone vortex** (`--synthetic-vmax`):
   - **Holland (1980) Radial Pressure & Gradient-Wind Profile**:
     $$P(r) = P_c + (P_{\text{std}} - P_c)\exp\!\left[-\left(\frac{R_{\text{mw}}}{r}\right)^B\right], \qquad B = \text{clip}\!\left(\frac{\rho_a e V_{\max}^2}{P_{\text{std}} - P_c}, \; 1.05, \; 2.4\right)$$
     $$V_g(r) = \sqrt{\frac{B(P_{\text{std}} - P_c)}{\rho_a}\left(\frac{R_{\text{mw}}}{r}\right)^B \exp\!\left[-\left(\frac{R_{\text{mw}}}{r}\right)^B\right] + \left(\frac{r |f|}{2}\right)^2} - \frac{r |f|}{2}$$
     Rotated by $\theta + s_{\text{hemi}}\left(\frac{\pi}{2} + 20^\circ\right)$ ($s_{\text{hemi}} = +1$ CCW in NH, $-1$ CW in SH) with $0.85$ marine boundary-layer reduction to produce physically realistic cross-isobaric cyclonic inflow anywhere on Earth.
3. **Initial Ocean State $[h_0, u_0, v_0]$**: Streams the closest live `stofs_2d_glo` cycle from `s3://noaa-gestofs-pds`, or cold-starts smoothly from hydrostatic inverted-barometer equilibrium $h_0 = \frac{P_{\text{std}} - P_{\text{atm}}(t_0)}{\rho_w g} \cdot M_{\text{wet}}$.

---

## 6. Setup, Global Multi-Basin Training & Live Forecast CLI

### Environment Setup
```bash
python3 -m venv venv
./venv/bin/pip install -r ai_engine/requirements.txt

# Optional: authenticate Google Earth Engine & Hugging Face CLI
./venv/bin/earthengine authenticate
hf auth login
```

### Global Multi-Basin ETL & PINN Training
```bash
# 1. Inspect the 48-event 6-basin global catalog (or add --sync-ibtracs to refresh from NOAA IBTrACS)
./venv/bin/python ai_engine/ingestion/global_catalog.py

# 2. Extract interleaved multi-basin unstructured surge + velocity slices from NOAA STOFS-2D-Global S3
./venv/bin/python ai_engine/ingestion/batch_orchestrator.py 24

# 3. Fetch global Copernicus GLO-30 + ETOPO1 patch meshes & ERA5 wind + MSLP cubes (auto-falls back to ERDDAP/Open-Meteo)
./venv/bin/python ai_engine/ingestion/gee_ingestion.py

# 4. Build 7-variable 256x256 structured training tensors (with Poisson + Coriolis Ekman currents)
./venv/bin/python ai_engine/processing/mesh_interpolator.py --overwrite

# 5. Train the 19-channel Global Spherical PINN (~1.23 GB peak VRAM on RTX 4050)
./venv/bin/python ai_engine/train.py --epochs 15 --batch-size 2

# 6. Evaluate 24-hour autoregressive rollouts across held-out validation storms
./venv/bin/python ai_engine/eval_rollout.py --all-val

# 7. Sync dataset & best global checkpoint to private Hugging Face Dataset repo
./venv/bin/python ai_engine/ingestion/hf_archive.py push --checkpoints
```

### Live Operational & Historical Global Forecasting (`predict_global.py`)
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

### Running the Physics & Invariance Test Suite
```bash
./venv/bin/python -m unittest discover -s ai_engine/tests -v
./venv/bin/python ai_engine/models/surge_unet.py
```
