# gee_ingestion.py


from pathlib import Path
from scipy.interpolate import RegularGridInterpolator

import numpy as np
import pandas as pd
import xarray as xr

import argparse, io, logging, math, requests, rioxarray, sys, zipfile


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import DEFAULT_PATCH, NC_COMP, PROCESSED_DIR, RAW_DIR, STD_ATM_PA, UNSTRUCTURED_DIR, DomainPatch, canonical_lon


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


GCP_PROJECT_ID = 'cyclone-forecaster-509919'
OPEN_METEO_ARCHIVE_URL = 'https://archive-api.open-meteo.com/v1/era5'
ERDDAP_ETOPO_BASE = 'https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_60s.nc'


def fetch_open_meteo_meteo_cube(patch: DomainPatch, raw_times: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
        Zero-auth global historical fallback using Open-Meteo ERA5 API when GEE ERA5 lags recent dates or GEE credentials are unavailable.
        Samples a 5x5 control lattice across the DomainPatch & bilinearly interpolates (u10, v10, msl_pa) onto (T, 256, 256).
    """

    start_date = raw_times[0].strftime('%Y-%m-%d')
    end_date = raw_times[-1].strftime('%Y-%m-%d')
    ctrl_lats = np.linspace(patch.lat_min, patch.lat_max, 5, dtype = np.float64)
    ctrl_lons_local = np.linspace(patch.lon_min, patch.lon_max, 5, dtype = np.float64)

    grid_lats = []
    grid_lons_api = []

    for la in ctrl_lats:
        for lo in ctrl_lons_local:
            grid_lats.append(round(float(la), 4))
            grid_lons_api.append(round(canonical_lon(float(lo)), 4))

    params = {
        'latitude': ','.join(map(str, grid_lats)),
        'longitude': ','.join(map(str, grid_lons_api)),
        'start_date': start_date,
        'end_date': end_date,
        'hourly': 'wind_speed_10m,wind_direction_10m,pressure_msl',
        'wind_speed_unit': 'ms',
        'timezone': 'UTC'
    }

    logging.info(f"[{patch.patch_id}] Querying Open-Meteo ERA5 global grid ({start_date} -> {end_date})...")

    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params = params, timeout = 90)
    resp.raise_for_status()
    payload = resp.json()
    records = payload if isinstance(payload, list) else [payload]

    if len(records) != 25:
        raise RuntimeError(f"Expected 25 Open-Meteo lattice points, got {len(records)}.")

    api_times = pd.to_datetime(records[0]['hourly']['time'])
    n_api_t = len(api_times)

    u_lat_lon = np.zeros((n_api_t, 5, 5), dtype = np.float32)
    v_lat_lon = np.zeros((n_api_t, 5, 5), dtype = np.float32)
    msl_lat_lon = np.full((n_api_t, 5, 5), STD_ATM_PA, dtype = np.float32)

    for idx, rec in enumerate(records):
        iy, ix = divmod(idx, 5)
        hourly = rec['hourly']
        units = rec.get('hourly_units', {})
        if (rec.get('utc_offset_seconds') != 0 or units.get('pressure_msl') != 'hPa'
                or units.get('wind_speed_10m') != 'm/s' or units.get('wind_direction_10m') != '°'
                or not api_times.equals(pd.to_datetime(hourly['time']))):
            raise ValueError('Unexpected weather units, time axis or UTC offset')
        wspd = np.asarray(hourly['wind_speed_10m'], dtype = np.float32)
        wdir_deg = np.asarray(hourly['wind_direction_10m'], dtype = np.float32)
        p_hpa = np.asarray(hourly['pressure_msl'], dtype = np.float32)

        # Meteorological wind direction (deg FROM which wind blows) -> oceanographic vector components (TOWARD East u, North v)
        rad = np.deg2rad(wdir_deg)
        u_lat_lon[:, iy, ix] = -wspd*np.sin(rad)
        v_lat_lon[:, iy, ix] = -wspd*np.cos(rad)
        msl_lat_lon[:, iy, ix] = p_hpa*100.0

    # Align timestamps onto exact storm raw_times
    time_indexer = api_times.get_indexer(raw_times)
    if np.any(time_indexer < 0):
        raise ValueError('Weather archive lacks requested timestamps')
    u_sel = u_lat_lon[time_indexer]
    v_sel = v_lat_lon[time_indexer]
    msl_sel = msl_lat_lon[time_indexer]
    if not all(np.isfinite(v).all() for v in (u_sel, v_sel, msl_sel)):
        raise ValueError('Missing weather values')

    target_lat, target_lon = patch.grid_1d()
    tgt_y, tgt_x = np.meshgrid(target_lat, target_lon, indexing = 'ij')
    pts = np.stack([tgt_y.ravel(), tgt_x.ravel()], axis = -1)

    num_t = len(raw_times)
    u_out = np.empty((num_t, patch.resolution, patch.resolution), dtype = np.float32)
    v_out = np.empty_like(u_out)
    msl_out = np.empty_like(u_out)

    t_coords = np.arange(num_t, dtype = np.float64)
    for arr_in, arr_out in ((u_sel, u_out), (v_sel, v_out), (msl_sel, msl_out)):
        rgi = RegularGridInterpolator((t_coords, ctrl_lats, ctrl_lons_local), arr_in, bounds_error = False, fill_value = None)

        for ti in range(num_t):
            t_pts = np.column_stack([np.full(pts.shape[0], ti, dtype = np.float64), pts])
            arr_out[ti] = rgi(t_pts).reshape(patch.resolution, patch.resolution).astype(np.float32)

    return u_out, v_out, msl_out


def fetch_erddap_topo_nc(patch: DomainPatch, output_path: Path | None = None) -> Path:
    """
        Zero-auth global 1-arcmin topo-bathymetry fallback via NOAA CoastWatch ERDDAP (ETOPO 2022 bedrock/ice) when GEE is unavailable.
    """

    out_nc = Path(output_path) if output_path else (RAW_DIR/f'etopo2022_{patch.patch_id}.nc')
    if out_nc.exists():

        return out_nc

    lat_1d, lon_1d = patch.grid_1d()
    segments = patch.bbox_segments_wgs84(buffer_deg = 0.08)
    seg_arrays = []

    for west, south, east, north in segments:
        query = f"{ERDDAP_ETOPO_BASE}?z[({south:.4f}):1:({north:.4f})][({west:.4f}):1:({east:.4f})]"
        logging.info(f"[{patch.patch_id}] Fetching global ETOPO 2022 slice via NOAA ERDDAP [{west:.2f}..{east:.2f}, {south:.2f}..{north:.2f}]...")
        resp = requests.get(query, timeout = 120)
        resp.raise_for_status()

        with xr.open_dataset(io.BytesIO(resp.content), engine = 'h5netcdf') as eds:
            var_name = 'z' if 'z' in eds.data_vars else list(eds.data_vars)[0]
            da = eds[var_name].load()
            lon_coord = 'longitude' if 'longitude' in da.coords else 'x'
            lat_coord = 'latitude' if 'latitude' in da.coords else 'y'
            da = da.assign_coords({lon_coord: patch.wrap_lon(da[lon_coord].values)}).sortby(lon_coord).sortby(lat_coord)
            seg_arrays.append(da.rename({lon_coord: 'x', lat_coord: 'y'}))

    merged = xr.concat(seg_arrays, dim = 'x').sortby('x') if len(seg_arrays) > 1 else seg_arrays[0]
    sampled = merged.interp(x = lon_1d, y = lat_1d, method = 'linear')
    topo_grid = np.nan_to_num(sampled.values, nan = 0.0).astype(np.float32)

    out_ds = xr.Dataset(
        {'topo': (['y', 'x'], topo_grid)},
        coords = {'y': lat_1d, 'x': lon_1d},
        attrs = patch.to_attrs()
    )
    out_nc.parent.mkdir(parents = True, exist_ok = True)
    out_ds.to_netcdf(out_nc, engine = 'h5netcdf', encoding = {'topo': NC_COMP})

    logging.info(f"[{patch.patch_id}] Saved ERDDAP global topo-bathymetry mesh: {out_nc.name}")

    return out_nc


class GEEDataFetcher:

    """Automates global extraction of Copernicus GLO-30 + ETOPO1 GeoTIFFs & dynamic ERA5 wind+pressure cubes from Google Earth Engine."""

    def __init__(self, project_id: str = GCP_PROJECT_ID):
        self.project_id = project_id
        self.ee = None

        try:
            import ee
            ee.Initialize(project = project_id)
            self.ee = ee
            logging.info("Earth Engine API authenticated & connected.")
        except Exception as e:
            logging.warning(f"Earth Engine unavailable ({e}). Will use zero-auth NOAA ERDDAP / Open-Meteo global fallbacks.")

    def _download_gee_bbox_tif(self, image, bbox: tuple[float, float, float, float], scale: int, output_path: Path):
        ee = self.ee
        output_path = Path(output_path)
        output_path.parent.mkdir(parents = True, exist_ok = True)

        # geodesic=False prevents GEE from inverting wide/high-lat bounding boxes
        region = ee.Geometry.BBox(*bbox)
        url = image.getDownloadURL({'region': region, 'scale': scale, 'format': 'GEO_TIFF', 'crs': 'EPSG:4326'})

        res = requests.get(url, timeout = 150)
        if res.status_code != 200:
            raise RuntimeError(f"GEE HTTP {res.status_code}: {res.text[:240]}")

        try:
            with zipfile.ZipFile(io.BytesIO(res.content)) as z:
                for file_name in z.namelist():
                    if file_name.endswith('.tif'):
                        output_path.write_bytes(z.read(file_name))
                        break
        except zipfile.BadZipFile:
            output_path.write_bytes(res.content)

    def _sample_patch_from_gee_image(self, image, patch: DomainPatch, scale: int, fill_nan: float | None = 0.0) -> np.ndarray:
        """Samples a 1-band or N-band GEE image onto patch.grid_1d(), splitting cleanly across the +/-180 antimeridian when required."""

        lat_1d, lon_1d = patch.grid_1d()
        segments = patch.bbox_segments_wgs84(buffer_deg = 0.08)
        seg_das = []

        for idx, bbox in enumerate(segments):
            tmp_tif = PROCESSED_DIR/f"tmp_gee_{patch.patch_id}_seg{idx}_{scale}.tif"

            try:
                self._download_gee_bbox_tif(image, bbox, scale, tmp_tif)

                with rioxarray.open_rasterio(tmp_tif, masked = True) as da:
                    if da.rio.crs and da.rio.crs.to_epsg() != 4326:
                        da = da.rio.reproject('EPSG:4326')

                    da_mem = da.load()
                    da_mem = da_mem.assign_coords(x = patch.wrap_lon(da_mem['x'].values)).sortby('x').sortby('y')
                    seg_das.append(da_mem)
            finally:
                if tmp_tif.exists():
                    tmp_tif.unlink()

        combined = xr.concat(seg_das, dim = 'x').sortby('x') if len(seg_das) > 1 else seg_das[0]
        sampled = combined.interp(x = lon_1d, y = lat_1d, method = 'linear').values.astype(np.float32)

        if fill_nan is not None:
            sampled = np.nan_to_num(sampled, nan = fill_nan)

        return sampled

    def ensure_patch_topography(self, patch: DomainPatch) -> Path:
        """
            Builds & caches a global 256x256 unified topo-bathymetry GeoTIFF/NetCDF for any DomainPatch on Earth:
            - Terrestrial DEM: Copernicus GLO-30 (-90 deg to +90 deg global coverage, surpassing SRTM's 60N/56S limit)
            - Ocean Bathymetry: NOAA ETOPO1 bedrock
            - Automatic zero-auth fallback: NOAA ERDDAP ETOPO 2022 if GEE is offline.
        """

        unified_nc = RAW_DIR/f'topo_{patch.patch_id}.nc'
        if unified_nc.exists():

            return unified_nc

        # Reuse legacy Odisha raw GeoTIFFs automatically when present
        legacy_bathy = RAW_DIR/'bathymetry_bay_of_bengal.tif'
        legacy_srtm = RAW_DIR/'srtm_puri.tif'
        if patch.patch_id == 'odisha_ind' and legacy_bathy.exists():
            lat_1d, lon_1d = patch.grid_1d()
            with rioxarray.open_rasterio(legacy_bathy, masked = True) as bda:
                bathy = np.nan_to_num(bda.squeeze().interp(x = lon_1d, y = lat_1d, method = 'linear').values, nan = 0.0).astype(np.float32)

            if legacy_srtm.exists():
                with rioxarray.open_rasterio(legacy_srtm, masked = True) as lda:
                    land = lda.squeeze().interp(x = lon_1d, y = lat_1d, method = 'linear').values.astype(np.float32)
                    valid_land = (~np.isnan(land)) & (land > 0.0)
                    bathy[valid_land] = land[valid_land]

            ds_out = xr.Dataset({'topo': (['y', 'x'], bathy)}, coords = {'y': lat_1d, 'x': lon_1d}, attrs = patch.to_attrs())
            ds_out.to_netcdf(unified_nc, engine = 'h5netcdf', encoding = {'topo': NC_COMP})
            logging.info(f"[{patch.patch_id}] Cached unified topo mesh from local GeoTIFFs -> {unified_nc.name}")

            return unified_nc

        if self.ee is None:

            return fetch_erddap_topo_nc(patch, output_path = unified_nc)

        ee = self.ee
        lat_1d, lon_1d = patch.grid_1d()

        try:
            logging.info(f"[{patch.patch_id}] Fetching global ETOPO1 ocean bathymetry & Copernicus GLO-30 land DEM via GEE...")
            bathy_img = ee.Image('NOAA/NGDC/ETOPO1').select('bedrock')
            topo = self._sample_patch_from_gee_image(bathy_img, patch, scale = 1800, fill_nan = 0.0).squeeze()

            glo30 = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic()
            land_only = glo30.updateMask(glo30.gt(0))
            land = self._sample_patch_from_gee_image(land_only, patch, scale = 250, fill_nan = None).squeeze()

            valid_land = (~np.isnan(land)) & (land > 0.0)
            topo[valid_land] = land[valid_land]

            ds_out = xr.Dataset({'topo': (['y', 'x'], topo.astype(np.float32))}, coords = {'y': lat_1d, 'x': lon_1d}, attrs = patch.to_attrs())
            ds_out.to_netcdf(unified_nc, engine = 'h5netcdf', encoding = {'topo': NC_COMP})
            logging.info(f"[{patch.patch_id}] Cached global fused Copernicus+ETOPO1 mesh -> {unified_nc.name}")

            return unified_nc
        except Exception as gee_err:
            logging.warning(f"[{patch.patch_id}] GEE topo fetch failed ({gee_err}); falling back to NOAA ERDDAP ETOPO 2022.")

            return fetch_erddap_topo_nc(patch, output_path = unified_nc)

    def fetch_storm_meteo_for_nc(self, unstructured_nc_path: Path, patch: DomainPatch | None = None) -> Path:
        """
            Extracts hourly 10m wind vectors (wind_u, wind_v) AND Mean Sea-Level Pressure (msl, in Pa) matching unstructured_nc_path timestamps,
            saving processed/meteo_{event_tag}.nc on the storm's exact 256x256 DomainPatch.
        """

        unstructured_nc_path = Path(unstructured_nc_path)
        event_tag = unstructured_nc_path.stem.replace('unstructured_surge_', '')
        out_meteo_nc = PROCESSED_DIR/f'meteo_{event_tag}.nc'

        if out_meteo_nc.exists():
            logging.info(f"Meteo forcing {out_meteo_nc.name} already exists. Skipping.")

            return out_meteo_nc

        with xr.open_dataset(unstructured_nc_path, engine = 'h5netcdf') as ds:
            raw_times = pd.to_datetime(ds['time'].values)
            num_t = len(raw_times)
            patch = patch or DomainPatch.from_dataset(ds)

        target_lat, target_lon = patch.grid_1d()
        u_bands = v_bands = msl_bands = None
        weather_source = 'GEE ERA5 reanalysis'

        if self.ee is not None:
            ee = self.ee
            t_start = raw_times[0].strftime(r'%Y-%m-%dT%H:%M:%S')
            t_end = (raw_times[-1] + pd.Timedelta(hours = 1)).strftime(r'%Y-%m-%dT%H:%M:%S')

            try:
                logging.info(f"[{event_tag}] Querying GEE ECMWF/ERA5/HOURLY (wind_10m + msl) from {t_start} to {t_end} ({num_t} steps)...")
                era5_col = (
                    ee.ImageCollection('ECMWF/ERA5/HOURLY')
                    .filterDate(t_start, t_end).sort('system:time_start')
                    .select(['u_component_of_wind_10m', 'v_component_of_wind_10m', 'mean_sea_level_pressure'])
                )

                if era5_col.size().getInfo() > 0:
                    dates = pd.to_datetime(era5_col.aggregate_array('system:time_start').getInfo(), unit='ms', utc=True)
                    if not np.array_equal(dates.tz_localize(None).values, raw_times.values):
                        raise ValueError('ERA5 timestamps do not match ADCIRC')
                    multiband_img = era5_col.toBands()
                    data = self._sample_patch_from_gee_image(multiband_img, patch, scale = 10000, fill_nan = None)
                    if data.shape[0] != 3*num_t or not np.isfinite(data).all() or (data[2::3] < 50000).any():
                        raise ValueError('Incomplete ERA5 fields')

                    # toBands() alternates [t0_u, t0_v, t0_msl, t1_u, t1_v, t1_msl, ...]
                    u_bands = data[0::3, :, :]
                    v_bands = data[1::3, :, :]
                    msl_bands = data[2::3, :, :]
                else:
                    logging.warning(f"[{event_tag}] GEE ECMWF/ERA5/HOURLY has 0 bands for {t_start}..{t_end}; switching to Open-Meteo ERA5.")
            except Exception as era5_err:
                logging.warning(f"[{event_tag}] GEE ERA5 query failed ({era5_err}); switching to Open-Meteo ERA5.")

        if u_bands is None:
            weather_source = "Open-Meteo ERA5 reanalysis"
            u_bands, v_bands, msl_bands = fetch_open_meteo_meteo_cube(patch, raw_times)

        meteo_ds = xr.Dataset(
            {
                'wind_u': (['time', 'y', 'x'], u_bands.astype(np.float32)),
                'wind_v': (['time', 'y', 'x'], v_bands.astype(np.float32)),
                'msl': (['time', 'y', 'x'], msl_bands.astype(np.float32)),
            },
            coords = {'time': raw_times.values, 'y': (['y'], target_lat), 'x': (['x'], target_lon)},
            attrs = patch.to_attrs()
        )
        meteo_ds.attrs.update(weather_source=weather_source, weather_cycle_utc='not_applicable_reanalysis')
        for k in meteo_ds.data_vars:
            meteo_ds[k].attrs['units'] = 'Pa' if k == 'msl' else 'm s-1'
        meteo_ds.to_netcdf(out_meteo_nc, engine = 'h5netcdf', encoding = {v: NC_COMP for v in meteo_ds.data_vars})

        logging.info(f"[{event_tag}] Saved 256x256 global ERA5 wind+pressure cube: {out_meteo_nc.name}")

        return out_meteo_nc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "Fetches global per-patch Copernicus+ETOPO1 topography & ERA5 hourly wind+pressure cubes.")
    parser.add_argument('--project', default = GCP_PROJECT_ID, help = "Google Cloud Project ID registered for Earth Engine.")
    args = parser.parse_args()

    fetcher = GEEDataFetcher(project_id = args.project)
    unstructured_files = sorted(UNSTRUCTURED_DIR.glob('unstructured_surge_*.nc'))

    if not unstructured_files:
        logging.info(f"No storm files in {UNSTRUCTURED_DIR}; ensuring default patch topography ({DEFAULT_PATCH.patch_id})...")
        fetcher.ensure_patch_topography(DEFAULT_PATCH)
    else:
        seen_patches: set[str] = set()

        for raw_nc in unstructured_files:
            try:
                with xr.open_dataset(raw_nc, engine = 'h5netcdf') as ds:
                    patch = DomainPatch.from_dataset(ds)

                if patch.patch_id not in seen_patches:
                    fetcher.ensure_patch_topography(patch)
                    seen_patches.add(patch.patch_id)

                fetcher.fetch_storm_meteo_for_nc(raw_nc, patch = patch)
            except Exception as storm_err:
                logging.warning(f"Skipping ingestion for {raw_nc.name}: {storm_err}")
