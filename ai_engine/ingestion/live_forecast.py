# live_forecast.py


from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay

import numpy as np
import pandas as pd
import xarray as xr

import io, logging, math, requests, s3fs, sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import (
    DEFAULT_SPAN_DEG,
    GRAVITY,
    GRID_RES,
    OMEGA_EARTH,
    R_EARTH_M,
    RHO_AIR,
    RHO_WATER,
    STD_ATM_PA,
    DomainPatch,
    canonical_lon,
    slugify_coords,
)
from ingestion.gee_ingestion import fetch_open_meteo_meteo_cube


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


NHC_ACTIVE_URL = 'https://www.nhc.noaa.gov/CurrentStorms.json'
GDACS_TC_URL = 'https://www.gdacs.org/gdacsapi/api/events/geteventlist/MAP?eventtypes=TC'
IBTRACS_ACTIVE_URL = 'https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.ACTIVE.list.v04r01.csv'
OPEN_METEO_GFS_URL = 'https://api.open-meteo.com/v1/forecast'

STOFS_BUCKET = 'noaa-gestofs-pds'
S3_LIVE_CONFIG = {'connect_timeout': 15, 'read_timeout': 120, 'retries': {'max_attempts': 4, 'mode': 'adaptive'}}
S3_CLIENT_KWARGS = {'region_name': 'us-east-1', 'endpoint_url': 'https://s3.us-east-1.amazonaws.com'}


@dataclass(frozen = True)
class ActiveCyclone:

    """Represents a live active tropical/subtropical cyclone anywhere on Earth."""

    storm_id: str
    name: str
    basin: str
    lat: float
    lon: float
    max_wind_kt: float | None = None
    min_pressure_hpa: float | None = None
    movement: str = ''
    source: str = 'LIVE'

    def to_patch(self, span_deg: float = DEFAULT_SPAN_DEG) -> DomainPatch:
        safe_name = ''.join(ch for ch in self.name.lower() if ch.isalnum())[:12] or 'active'
        pid = f"{self.basin.lower()}_{safe_name}_{slugify_coords(self.lat, self.lon)}"

        return DomainPatch(patch_id = pid, center_lat = self.lat, center_lon = self.lon, span_deg = span_deg, resolution = GRID_RES)


def _infer_basin_from_coords(lat: float, lon: float) -> str:
    c_lon = canonical_lon(lat if False else lon)
    if lat >= 0.0:
        if -100.0 <= c_lon <= -5.0:

            return 'NA'
        if c_lon < -100.0 or c_lon > 180.0:

            return 'EP'
        if 100.0 <= c_lon <= 180.0:

            return 'WP'

        return 'NI'
    else:
        if 20.0 <= c_lon < 135.0:

            return 'SI'

        return 'SP'


def fetch_active_global_cyclones(timeout: int = 20) -> list[ActiveCyclone]:
    """
        Discovers currently active tropical cyclones across ALL global basins by querying:
        1. NOAA National Hurricane Center (NHC: North Atlantic, East/Central Pacific)
        2. NOAA IBTrACS ACTIVE best-track feed (All WMO Regional Specialized Meteorological Centres + JTWC)
        3. UN/EC GDACS Global Tropical Cyclone Alert API
    """

    discovered: list[ActiveCyclone] = []

    def _is_duplicate(lat: float, lon: float) -> bool:
        for existing in discovered:
            dlon = ((lon - existing.lon + 180.0)%360.0) - 180.0
            if math.hypot(lat - existing.lat, dlon) < 2.2:

                return True

        return False

    # 1. NOAA NHC CurrentStorms.json
    try:
        r = requests.get(NHC_ACTIVE_URL, timeout = timeout)
        if r.status_code == 200:
            for st in r.json().get('activeStorms', []):
                lat = float(st.get('latitudeNumeric', 0.0))
                lon = canonical_lon(float(st.get('longitudeNumeric', 0.0)))
                if not _is_duplicate(lat, lon):
                    discovered.append(ActiveCyclone(
                        storm_id = str(st.get('id', 'NHC')),
                        name = str(st.get('name', 'Unnamed')),
                        basin = _infer_basin_from_coords(lat, lon),
                        lat = lat,
                        lon = lon,
                        max_wind_kt = float(st['intensity']) if st.get('intensity') is not None else None,
                        min_pressure_hpa = float(st['pressure']) if st.get('pressure') is not None else None,
                        movement = str(st.get('movementText', '')),
                        source = 'NOAA-NHC'
                    ))
    except Exception as nhc_err:
        logging.debug(f"NHC active feed unreachable: {nhc_err}")

    # 2. NOAA IBTrACS ACTIVE global stream (JTWC + JMA + IMD + MFR + BoM + FMS + NHC)
    try:
        r = requests.get(IBTRACS_ACTIVE_URL, timeout = timeout)
        if r.status_code == 200 and len(r.text) > 200:
            df = pd.read_csv(io.StringIO(r.text), skiprows = [1], low_memory = False)
            if not df.empty and 'SID' in df.columns:
                df['ISO_DT'] = pd.to_datetime(df['ISO_TIME'], errors = 'coerce', utc = True)
                cutoff = datetime.now(timezone.utc) - timedelta(days = 3)

                for sid, grp in df.groupby('SID'):
                    grp_sorted = grp.sort_values('ISO_DT')
                    last = grp_sorted.iloc[-1]
                    if pd.isna(last['ISO_DT']) or last['ISO_DT'].to_pydatetime() < cutoff:
                        continue

                    lat = float(pd.to_numeric(last.get('LAT'), errors = 'coerce'))
                    lon = canonical_lon(float(pd.to_numeric(last.get('LON'), errors = 'coerce')))
                    if math.isnan(lat) or math.isnan(lon) or _is_duplicate(lat, lon):
                        continue

                    w_kt = pd.to_numeric(last.get('USA_WIND'), errors = 'coerce')
                    if pd.isna(w_kt):
                        w_kt = pd.to_numeric(last.get('WMO_WIND'), errors = 'coerce')

                    p_hpa = pd.to_numeric(last.get('USA_PRES'), errors = 'coerce')
                    if pd.isna(p_hpa):
                        p_hpa = pd.to_numeric(last.get('WMO_PRES'), errors = 'coerce')

                    basin = str(last.get('BASIN', '')).strip().upper() or _infer_basin_from_coords(lat, lon)
                    discovered.append(ActiveCyclone(
                        storm_id = str(sid),
                        name = str(last.get('NAME', 'ACTIVE_TC')).strip().title(),
                        basin = basin,
                        lat = lat,
                        lon = lon,
                        max_wind_kt = None if pd.isna(w_kt) else float(w_kt),
                        min_pressure_hpa = None if pd.isna(p_hpa) else float(p_hpa),
                        source = 'NOAA-IBTrACS-ACTIVE'
                    ))
    except Exception as ibt_err:
        logging.debug(f"IBTrACS active feed unreachable: {ibt_err}")

    # 3. GDACS Global Tropical Cyclone GeoJSON
    try:
        r = requests.get(GDACS_TC_URL, timeout = timeout)
        if r.status_code == 200:
            for feat in r.json().get('features', []):
                props = feat.get('properties', {})
                geom = feat.get('geometry', {})
                if geom.get('type') != 'Point' or not props.get('iscurrent', True):
                    continue

                coords = geom.get('coordinates', [0.0, 0.0])
                lon = canonical_lon(float(coords[0]))
                lat = float(coords[1])
                if _is_duplicate(lat, lon):
                    continue

                discovered.append(ActiveCyclone(
                    storm_id = f"GDACS_{props.get('eventid', 'TC')}",
                    name = str(props.get('eventname') or props.get('name') or 'ActiveTC').strip(),
                    basin = _infer_basin_from_coords(lat, lon),
                    lat = lat,
                    lon = lon,
                    source = 'GDACS-Global'
                ))
    except Exception as gdacs_err:
        logging.debug(f"GDACS active feed unreachable: {gdacs_err}")

    return discovered


def synthesize_holland_cyclone_meteo(
    patch: DomainPatch,
    forecast_hrs: int = 24,
    vmax_ms: float = 52.0,
    min_pressure_hpa: float = 945.0,
    rmw_km: float = 35.0,
    start_time_utc: datetime | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
        Generates an analytical translating Holland (1980) tropical cyclone 10m wind & sea-level pressure vortex for any global DomainPatch:
        - Counter-clockwise cyclonic inflow in Northern Hemisphere (lat >= 0)
        - Clockwise cyclonic inflow in Southern Hemisphere (lat < 0)
        Used for offline/sandbox verification & coastal 'what-if' scenario simulations.
    """

    t0 = (start_time_utc or datetime(2025, 9, 15, 0, 0, tzinfo = timezone.utc)).replace(tzinfo = None)
    times = pd.date_range(t0, periods = forecast_hrs + 1, freq = '1h')
    num_t = len(times)

    grid_lon, grid_lat = patch.meshgrid()
    hemi_sign = 1.0 if patch.center_lat >= 0.0 else -1.0
    f_abs = np.abs(2.0*OMEGA_EARTH*np.sin(np.deg2rad(grid_lat))).astype(np.float32)

    p_env_pa = STD_ATM_PA
    p_cen_pa = float(min_pressure_hpa)*100.0
    dp_pa = max(p_env_pa - p_cen_pa, 1500.0)
    b_holland = float(np.clip((RHO_AIR*math.e*(vmax_ms**2))/dp_pa, 1.05, 2.4))
    rmw_m = rmw_km*1000.0

    # Translate eye poleward & slightly westward across the patch over the forecast window
    track_lats = np.linspace(patch.center_lat - 0.8*hemi_sign, patch.center_lat + 0.6*hemi_sign, num_t)
    track_lons = np.linspace(patch.center_lon + 0.7, patch.center_lon - 0.5, num_t)

    wind_u = np.zeros((num_t, patch.resolution, patch.resolution), dtype = np.float32)
    wind_v = np.zeros_like(wind_u)
    msl_pa = np.full_like(wind_u, p_env_pa)

    inflow_angle = np.deg2rad(20.0) # Cross-isobaric frictional boundary-layer inflow toward eye

    for ti in range(num_t):
        clat = track_lats[ti]
        clon = track_lons[ti]
        dy_m = np.deg2rad(grid_lat - clat)*R_EARTH_M
        dx_m = np.deg2rad(grid_lon - clon)*R_EARTH_M*np.cos(np.deg2rad(0.5*(grid_lat + clat)))
        r_m = np.maximum(np.hypot(dx_m, dy_m), 500.0)

        ratio_b = (rmw_m/r_m)**b_holland
        exp_term = np.exp(-ratio_b)
        msl_pa[ti] = (p_cen_pa + dp_pa*exp_term).astype(np.float32)

        # Gradient wind balance V_g(r) with 0.85 surface reduction factor
        vg = np.sqrt(np.maximum((b_holland*dp_pa/(RHO_AIR))*ratio_b*exp_term + ((0.5*r_m*f_abs)**2), 0.0)) - 0.5*r_m*f_abs
        v10 = 0.85*vg

        theta = np.arctan2(dy_m, dx_m)
        # Tangential unit vector: (-sin(theta), +cos(theta)) for NH CCW; (+sin(theta), -cos(theta)) for SH CW; plus inward radial inflow (-cos(theta), -sin(theta))
        rot_angle = theta + hemi_sign*(0.5*math.pi + inflow_angle)
        wind_u[ti] = (v10*np.cos(rot_angle)).astype(np.float32)
        wind_v[ti] = (v10*np.sin(rot_angle)).astype(np.float32)

    return wind_u, wind_v, msl_pa, times.values.astype('datetime64[ns]')


def fetch_live_or_historical_meteo(
    patch: DomainPatch,
    forecast_hrs: int = 24,
    start_date: str | None = None,
    synthetic_vmax_ms: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
        Fetches (wind_u, wind_v, msl_pa, times_np, meteo_source_label) for any global DomainPatch:
        1. Explicit parametric Holland cyclone when synthetic_vmax_ms is requested
        2. Historical replay via Open-Meteo ERA5 when start_date (YYYY-MM-DD) is provided
        3. Live operational global forecast via Open-Meteo GFS 0.25 deg seamless API
    """

    if synthetic_vmax_ms is not None:
        dt_start = datetime.strptime(start_date, '%Y-%m-%d') if start_date else None
        wu, wv, msl, times = synthesize_holland_cyclone_meteo(patch, forecast_hrs = forecast_hrs, vmax_ms = synthetic_vmax_ms, start_time_utc = dt_start)

        return wu, wv, msl, times, f"Holland-1980-Vortex(Vmax={synthetic_vmax_ms:.0f}m/s)"

    if start_date:
        t0 = pd.Timestamp(start_date)
        raw_times = pd.date_range(t0, periods = forecast_hrs + 1, freq = '1h')
        wu, wv, msl = fetch_open_meteo_meteo_cube(patch, raw_times)

        return wu, wv, msl, raw_times.values.astype('datetime64[ns]'), f"ERA5-Historical({start_date})"

    # Live Global GFS forecast on 5x5 patch lattice
    ctrl_lats = np.linspace(patch.lat_min, patch.lat_max, 5, dtype = np.float64)
    ctrl_lons_local = np.linspace(patch.lon_min, patch.lon_max, 5, dtype = np.float64)

    grid_lats = []
    grid_lons_api = []
    for la in ctrl_lats:
        for lo in ctrl_lons_local:
            grid_lats.append(round(float(la), 4))
            grid_lons_api.append(round(canonical_lon(float(lo)), 4))

    forecast_days = min(max(math.ceil((forecast_hrs + 6)/24.0), 2), 10)
    params = {
        'latitude': ','.join(map(str, grid_lats)),
        'longitude': ','.join(map(str, grid_lons_api)),
        'hourly': 'wind_speed_10m,wind_direction_10m,pressure_msl',
        'wind_speed_unit': 'ms',
        'forecast_days': forecast_days,
        'timezone': 'UTC',
    }

    logging.info(f"[{patch.patch_id}] Pulling live global GFS wind & MSLP forecast (+{forecast_hrs}h)...")
    resp = requests.get(OPEN_METEO_GFS_URL, params = params, timeout = 60)
    resp.raise_for_status()
    payload = resp.json()
    records = payload if isinstance(payload, list) else [payload]

    api_times = pd.to_datetime(records[0]['hourly']['time'])
    now_hr = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo = None)).floor('h')
    start_idx = int(np.clip(api_times.searchsorted(now_hr), 0, max(len(api_times) - forecast_hrs - 1, 0)))
    sel_slice = slice(start_idx, start_idx + forecast_hrs + 1)
    sel_times = api_times[sel_slice]
    num_t = len(sel_times)

    u_lat_lon = np.zeros((num_t, 5, 5), dtype = np.float32)
    v_lat_lon = np.zeros((num_t, 5, 5), dtype = np.float32)
    msl_lat_lon = np.full((num_t, 5, 5), STD_ATM_PA, dtype = np.float32)

    for idx, rec in enumerate(records):
        iy, ix = divmod(idx, 5)
        hourly = rec['hourly']
        wspd = np.asarray(hourly['wind_speed_10m'][sel_slice], dtype = np.float32)
        wdir = np.asarray(hourly['wind_direction_10m'][sel_slice], dtype = np.float32)
        p_hpa = np.asarray(hourly['pressure_msl'][sel_slice], dtype = np.float32)

        rad = np.deg2rad(wdir)
        u_lat_lon[:, iy, ix] = -np.nan_to_num(wspd, nan = 0.0)*np.sin(rad)
        v_lat_lon[:, iy, ix] = -np.nan_to_num(wspd, nan = 0.0)*np.cos(rad)
        msl_lat_lon[:, iy, ix] = np.nan_to_num(p_hpa, nan = 1013.25)*100.0

    target_lat, target_lon = patch.grid_1d()
    tgt_y, tgt_x = np.meshgrid(target_lat, target_lon, indexing = 'ij')
    pts = np.stack([tgt_y.ravel(), tgt_x.ravel()], axis = -1)
    t_coords = np.arange(num_t, dtype = np.float64)

    u_out = np.empty((num_t, patch.resolution, patch.resolution), dtype = np.float32)
    v_out = np.empty_like(u_out)
    msl_out = np.empty_like(u_out)

    for arr_in, arr_out in ((u_lat_lon, u_out), (v_lat_lon, v_out), (msl_lat_lon, msl_out)):
        rgi = RegularGridInterpolator((t_coords, ctrl_lats, ctrl_lons_local), arr_in, bounds_error = False, fill_value = None)
        for ti in range(num_t):
            t_pts = np.column_stack([np.full(pts.shape[0], ti, dtype = np.float64), pts])
            arr_out[ti] = rgi(t_pts).reshape(patch.resolution, patch.resolution).astype(np.float32)

    return u_out, v_out, msl_out, sel_times.values.astype('datetime64[ns]'), "Live-GFS-0.25deg"


def fetch_stofs_initial_ocean_state(
    patch: DomainPatch,
    topo_grid: np.ndarray,
    initial_msl_pa: np.ndarray,
    target_time: np.datetime64,
    allow_s3_probe: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
        Initializes [h_0, u_0, v_0] on any global DomainPatch:
        1. Attempts to stream the closest operational NOAA STOFS-2D-Global / GESTOFS snapshot from s3://noaa-gestofs-pds/
        2. Falls back cleanly to hydrostatic inverted-barometer ocean equilibrium h_0 = (101325 - msl_0)/(rho_w * g) on wet cells.
    """

    wet_mask = topo_grid < 0.0

    if allow_s3_probe:
        try:
            fs = s3fs.S3FileSystem(anon = True, default_block_size = 8*1024*1024, config_kwargs = S3_LIVE_CONFIG, client_kwargs = S3_CLIENT_KWARGS)
            tgt_ts = pd.Timestamp(target_time)
            candidate_dates = [(tgt_ts - pd.Timedelta(days = d)).strftime('%Y%m%d') for d in (0, 1, 2)]

            s3_cwl = None
            for d_str in candidate_dates:
                for prefix in ('stofs_2d_glo.', 'gestofs.'):
                    cand_dir = f"{STOFS_BUCKET}/{prefix}{d_str}"
                    if fs.exists(cand_dir):
                        files = fs.find(cand_dir)
                        cwl_list = sorted(f for f in files if f.endswith('.nc') and 'cwl' in f and 'max' not in f and 'vel' not in f and 'points' not in f)
                        if cwl_list:
                            s3_cwl = cwl_list[-1]
                            break
                if s3_cwl:
                    break

            if s3_cwl:
                logging.info(f"[{patch.patch_id}] Streaming initial ocean state from s3://{s3_cwl}...")
                with fs.open(s3_cwl, 'rb') as f:
                    with xr.open_dataset(f, engine = 'h5netcdf', drop_variables = ['nvel', 'nope', 'nbou', 'element']) as ds:
                        wrapped_x = patch.wrap_lon(ds['x'].values)
                        raw_y = ds['y'].values
                        buf = 0.30
                        mask = (
                            (wrapped_x >= patch.lon_min - buf)
                            & (wrapped_x <= patch.lon_max + buf)
                            & (raw_y >= patch.lat_min - buf)
                            & (raw_y <= patch.lat_max + buf)
                        )
                        node_idx = np.flatnonzero(mask)

                        if len(node_idx) >= 80:
                            ds_times = pd.to_datetime(ds['time'].values)
                            t_i = int(np.argmin(np.abs(ds_times - tgt_ts)))
                            node_dim = ds['x'].dims[0]

                            zeta_t0 = ds['zeta'].isel(time = t_i, **{node_dim: node_idx}).values.astype(np.float32)
                            zeta_t0 = np.where(np.abs(zeta_t0) > 50.0, 0.0, np.nan_to_num(zeta_t0, nan = 0.0))

                            pts = np.column_stack((wrapped_x[node_idx], raw_y[node_idx]))
                            grid_lon, grid_lat = patch.meshgrid()
                            tri = Delaunay(pts)
                            h0 = LinearNDInterpolator(tri, zeta_t0, fill_value = np.nan)(grid_lon, grid_lat)
                            gaps = np.isnan(h0) & wet_mask
                            if np.any(gaps):
                                h0[gaps] = NearestNDInterpolator(pts, zeta_t0)(grid_lon[gaps], grid_lat[gaps])

                            h0 = np.where(wet_mask, np.nan_to_num(h0, nan = 0.0), 0.0).astype(np.float32)
                            u0 = np.zeros_like(h0)
                            v0 = np.zeros_like(h0)

                            return h0, u0, v0, f"NOAA-STOFS-2D-Global({s3_cwl.split('/')[-2]})"
        except Exception as s3_err:
            logging.info(f"[{patch.patch_id}] STOFS live S3 snapshot unavailable ({s3_err}); using inverted-barometer cold start.")

    # Hydrostatic inverted-barometer sea-surface dome (~1 cm per hPa pressure drop)
    ib_dome = ((STD_ATM_PA - initial_msl_pa)/(RHO_WATER*GRAVITY)).astype(np.float32)
    h0 = np.where(wet_mask, np.clip(ib_dome, -1.5, 3.0), 0.0).astype(np.float32)
    u0 = np.zeros_like(h0)
    v0 = np.zeros_like(h0)

    return h0, u0, v0, "Inverted-Barometer-Equilibrium"
