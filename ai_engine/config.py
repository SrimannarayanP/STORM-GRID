# config.py


from dataclasses import dataclass
from pathlib import Path

import numpy as np

import os, re


BASE_DIR = Path(__file__).resolve().parent # __file__ is the path to config.py itself. .resolve() converts any relative path to absolute path & .parent steps up 1 level.


DATA_DIR = BASE_DIR/'data' # Root data folder
CHECKPOINTS_DIR = BASE_DIR/'checkpoints' # Folder where trained neural network wt files (.pt) are saved.

RAW_DIR = DATA_DIR/'raw' # Holds static seafloor/land elevation .tif GeoTIFF maps (DEMs - Digital Elevation Models) before storm processing.
UNSTRUCTURED_DIR = DATA_DIR/'raw_unstructured' # Holds 1D S3 ADCIRC node slices (1D vector of ADCIRC simulation results across mesh nodes, stored in S3 bucket).
PROCESSED_DIR = DATA_DIR/'processed' # Re-grid wind/pressure cubes, tidal harmonics & ADCIRC outputs to relocatable 2D grids (usually .nc NetCDF files)
TRAINING_TENSORS_DIR = DATA_DIR/'training_tensors' # Fused 7-var 256x256 NetCDF tensors for training (usually .nc NetCDF files)
FORECASTS_DIR = DATA_DIR/'forecasts' # Output folder where live predictions (.nc & .png maps) are saved.
BLACKLIST_PATH = DATA_DIR/'blacklist.txt' # Txt file recording storm IDs whose S3 data was missing or corrupt so batch_orchestrator.py skips them on future runs.
MANIFEST_PATH = DATA_DIR/'manifest.json' # JSON summary of all prep-ed training storm files (their ocean basic, hemisphere & time steps).
IBTRACS_CACHE_PATH = DATA_DIR/'ibtracs_cached_events.json' # Local JSON cache of historical storm tracks fetched from NOAA IBTrACS so you don't redownload a huge CSV on every run.

# Private Hugging Face Dataset Repo (defaults to global dataset namespace)
HF_DATASET_REPO = os.getenv('HF_DATASET_REPO', 'SrimanNar/global-cyclone-surge')

# Settings dict passed to xarray whenever saving .nc files.
# zlib: True turns on lossless HDF5/NetCDF zlib compression (exact float32 precision, ~4x smaller files)
NC_COMP = {'zlib' : True, 'complevel' : 4}

# Loops over all 6 folders at import time & creates them if missing.
# parents = True creates parent folders (data/) auto-ly.
# exist_ok = True prevents an err if the folder already exists.
for directory in (RAW_DIR, UNSTRUCTURED_DIR, PROCESSED_DIR, TRAINING_TENSORS_DIR, FORECASTS_DIR, CHECKPOINTS_DIR):
    directory.mkdir(parents = True, exist_ok = True)


# Planetary & Atmospheric Constants
R_EARTH_M = 6_371_000.0 # Mean radius of Earth (6371 km). Assuming spherical Earth for simplicity. This is used to convert lat/lon degrees to meters.
OMEGA_EARTH = 7.2921159e-5 # Earth's angular velocity (rad/s). Used for Coriolis force calc-ions.
STD_ATM_PA = 101_325.0 # Std sea-level atm pressure (Pa). Used as the 0-surge ref. Any drop or rise from this ref will deform the sea surface.
GRAVITY = 9.81 # Acceleration due to gravity (m/s^2). Used for wind stress & surge calc-ions.
RHO_AIR = 1.225 # Std sea-level air density (kg/m^3). Used for wind stress calc-ions.
RHO_WATER = 1025.0 # Std sea-level seawater density (kg/m^3). Used for surge calc-ions.

# Relocatable Grid Geometry Defaults - Fixes each movable patch to 256 × 256 pixels spanning 4.0° × 4.0° (~445 km tall, ~1.74 km per pixel - varies with latitude). This is a good balance b/w resolution & VRAM limits for training.
GRID_RES = 256
DEFAULT_SPAN_DEG = 4.0

# Neural Channel Dims:
# 16 ext forcing channels: [bathy, wind_u, wind_v, pressure_deficit, sin_lat, cos_lat, sin_lon, cos_lon, 8x local-phase tides]
# + 3 prev-step fluid channels: [surge_h, surge_u, surge_v] = 19 total input channels
SUBSTEPS_PER_HOUR = 12
DT_SECONDS = 3600.0 / SUBSTEPS_PER_HOUR
FORCING_CHANNELS = 16
FLUID_CHANNELS = 3
IN_CHANNELS = FORCING_CHANNELS + FLUID_CHANNELS

# Global Physical Scaling Constants (Covers Cat-5 super typhoons/hurricanes & deep subduction trenches)
MAX_TOPO = 8000.0
MAX_WIND = 85.0
MAX_PRESSURE_DEFICIT = 12000.0
MAX_SURGE = 12.0
MAX_VEL = 5.0


def canonical_lon(lon: float) -> float:
    """Normalizes any scalar longitude into [-180.0, 180.0)."""

    val = ((float(lon) + 180.0)%360.0) - 180.0

    return 180.0 if val == -180.0 and lon > 0 else val


def slugify_coords(lat: float, lon: float) -> str:
    """Formats a deterministic filesystem-safe patch ID from (lat, lon)."""

    c_lon = canonical_lon(lon)
    ns = 'N' if lat >= 0.0 else 'S'
    ew = 'E' if c_lon >= 0.0 else 'W'
    lat_str = f"{abs(lat):05.2f}".replace('.', 'p')
    lon_str = f"{abs(c_lon):06.2f}".replace('.', 'p')

    return f"patch_{lat_str}{ns}_{lon_str}{ew}"


@dataclass(frozen = True)
class DomainPatch:

    """
        Represents a relocatable, antimeridian-safe spherical patch (default 4 deg x 4 deg at 256x256) anywhere on Earth.
        Longitudes in grid_1d() are strictly monotonic around center_lon (e.g. [178.0, 182.0] across the Pacific Date Line), while wrap_lon() maps arbitrary
        [-180, 180] or [0, 360] source datasets seamlessly onto the local continuous coordinate frame.
    """

    patch_id: str
    center_lat: float
    center_lon: float
    span_deg: float = DEFAULT_SPAN_DEG
    resolution: int = GRID_RES

    def __post_init__(self):
        half = 0.5*float(self.span_deg)
        clamped_lat = float(np.clip(self.center_lat, -84.0 + half, 84.0 - half))
        norm_lon = canonical_lon(self.center_lon)
        clean_id = re.sub(r'[^a-zA-Z0-9_\-]', '_', str(self.patch_id)).strip('_') or slugify_coords(clamped_lat, norm_lon)

        object.__setattr__(self, 'patch_id', clean_id)
        object.__setattr__(self, 'center_lat', round(clamped_lat, 5))
        object.__setattr__(self, 'center_lon', round(norm_lon, 5))
        object.__setattr__(self, 'span_deg', float(self.span_deg))
        object.__setattr__(self, 'resolution', int(self.resolution))

    @property
    def lat_min(self) -> float:

        return self.center_lat - 0.5*self.span_deg

    @property
    def lat_max(self) -> float:

        return self.center_lat + 0.5*self.span_deg

    @property
    def lon_min(self) -> float:

        return self.center_lon - 0.5*self.span_deg

    @property
    def lon_max(self) -> float:

        return self.center_lon + 0.5*self.span_deg

    @property
    def crosses_antimeridian(self) -> bool:

        return (self.lon_min < -180.0) or (self.lon_max > 180.0)

    @property
    def hemisphere(self) -> str:

        return 'NH' if self.center_lat >= 0.0 else 'SH'

    def wrap_lon(self, lon_values):
        """Wraps arbitrary [-180, 180] or [0, 360] longitudes continuously into [center_lon - 180, center_lon + 180)."""

        arr = np.asarray(lon_values, dtype = np.float64)

        return self.center_lon + (((arr - self.center_lon + 180.0)%360.0) - 180.0)

    def grid_1d(self):
        """Returns (lat_1d, lon_1d) float32 coordinate vectors of shape (resolution,)."""

        lat_1d = np.linspace(self.lat_min, self.lat_max, self.resolution, dtype = np.float32)
        lon_1d = np.linspace(self.lon_min, self.lon_max, self.resolution, dtype = np.float32)

        return lat_1d, lon_1d

    def meshgrid(self):
        """Returns (grid_lon, grid_lat) float32 2D arrays of shape (Y: resolution, X: resolution)."""

        lat_1d, lon_1d = self.grid_1d()

        return np.meshgrid(lon_1d, lat_1d)

    def metric_spacings_m(self):
        """Returns (dx_row_m of shape (H, 1), dy_scalar_m) accounting for spherical meridian convergence cos(lat)."""

        lat_1d, lon_1d = self.grid_1d()
        dlat_rad = np.deg2rad(float(lat_1d[1] - lat_1d[0]))
        dlon_rad = np.deg2rad(float(lon_1d[1] - lon_1d[0]))
        dy_m = float(R_EARTH_M*dlat_rad)
        dx_row_m = (R_EARTH_M*np.cos(np.deg2rad(lat_1d))*dlon_rad).astype(np.float32)[:, None]

        return np.clip(dx_row_m, 200.0, None), dy_m

    def coriolis_f(self) -> np.ndarray:
        """Returns planetary vorticity f = 2*omega*sin(lat) of shape (H, 1) (>0 in NH, <0 in SH)."""

        lat_1d, _ = self.grid_1d()

        return (2.0*OMEGA_EARTH*np.sin(np.deg2rad(lat_1d))).astype(np.float32)[:, None]

    def bbox_segments_wgs84(self, buffer_deg: float = 0.05) -> list[tuple[float, float, float, float]]:
        """
            Returns 1 or 2 standard WGS84 [west, south, east, north] boxes within [-180, 180] for APIs (like GEE) that split across the +/-180 deg antimeridian.
        """

        south = max(-85.0, self.lat_min - buffer_deg)
        north = min(85.0, self.lat_max + buffer_deg)
        west = self.lon_min - buffer_deg
        east = self.lon_max + buffer_deg

        if west >= -180.0 and east <= 180.0:

            return [(west, south, east, north)]

        if west < -180.0:

            return [(west + 360.0, south, 180.0, north), (-180.0, south, east, north)]

        return [(west, south, 180.0, north), (-180.0, south, east - 360.0, north)]

    def to_attrs(self) -> dict:

        return {
            'patch_id': self.patch_id,
            'center_lat': float(self.center_lat),
            'center_lon': float(self.center_lon),
            'span_deg': float(self.span_deg),
            'resolution': int(self.resolution),
            'hemisphere': self.hemisphere
        }

    @classmethod
    def from_coords(cls, lat: float, lon: float, patch_id: str | None = None, span_deg: float = DEFAULT_SPAN_DEG, resolution: int = GRID_RES) -> 'DomainPatch':
        pid = patch_id or slugify_coords(lat, lon)

        return cls(patch_id = pid, center_lat = lat, center_lon = lon, span_deg = span_deg, resolution = resolution)

    @classmethod
    def from_dataset(cls, ds, fallback_patch_id: str = 'odisha_ind') -> 'DomainPatch':
        """Reconstructs DomainPatch from NetCDF global attrs, or infers bounds from legacy (y, x) coordinates."""

        attrs = getattr(ds, 'attrs', {}) or {}

        if 'center_lat' in attrs and 'center_lon' in attrs:

            return cls(
                patch_id = str(attrs.get('patch_id', slugify_coords(float(attrs['center_lat']), float(attrs['center_lon'])))),
                center_lat = float(attrs['center_lat']),
                center_lon = float(attrs['center_lon']),
                span_deg = float(attrs.get('span_deg', DEFAULT_SPAN_DEG)),
                resolution = int(attrs.get('resolution', GRID_RES))
            )

        if 'y' in ds and 'x' in ds:
            y_vals = np.asarray(ds['y'].values, dtype = np.float64)
            x_vals = np.asarray(ds['x'].values, dtype = np.float64)
            c_lat = 0.5*(float(np.nanmin(y_vals)) + float(np.nanmax(y_vals)))
            c_lon = 0.5*(float(np.nanmin(x_vals)) + float(np.nanmax(x_vals)))
            span = max(round(float(np.nanmax(y_vals) - np.nanmin(y_vals)), 3), 0.5)
            res = len(y_vals) if y_vals.ndim == 1 and len(y_vals) >= 16 else GRID_RES

            # Preserve legacy Bay of Bengal / Odisha naming when matching [84..88, 18..22]
            is_legacy_odisha = abs(c_lat - 20.0) < 0.6 and abs(c_lon - 86.0) < 0.6
            pid = fallback_patch_id if is_legacy_odisha else slugify_coords(c_lat, c_lon)

            return cls(patch_id = pid, center_lat = c_lat, center_lon = c_lon, span_deg = span, resolution = res)

        return DEFAULT_PATCH


# Legacy default patch alias (Odisha / Bay of Bengal) preserved for backward compatibility
DEFAULT_PATCH = DomainPatch(patch_id = 'odisha_ind', center_lat = 20.0, center_lon = 86.0, span_deg = DEFAULT_SPAN_DEG, resolution = GRID_RES)
LON_MIN, LON_MAX = DEFAULT_PATCH.lon_min, DEFAULT_PATCH.lon_max
LAT_MIN, LAT_MAX = DEFAULT_PATCH.lat_min, DEFAULT_PATCH.lat_max
