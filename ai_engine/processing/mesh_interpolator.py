# mesh_interpolator.py


from pathlib import Path
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

import numpy as np
import xarray as xr

import argparse, logging, rioxarray, sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import (
    DEFAULT_PATCH,
    GRAVITY,
    GRID_RES,
    MAX_VEL,
    NC_COMP,
    PROCESSED_DIR,
    RAW_DIR,
    RHO_AIR,
    RHO_WATER,
    STD_ATM_PA,
    TRAINING_TENSORS_DIR,
    UNSTRUCTURED_DIR,
    DomainPatch,
)


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


def build_poisson_continuity_solver(topo_grid: np.ndarray, dx_row_m: np.ndarray, dy_m: float):
    """
        Builds & LU-factorizes the coastline-agnostic 2D elliptic continuity operator:
            -div(H0 * grad(psi)) = dzeta/dt   with   u_cont = +grad(psi)
        Boundary conditions:
            - Arbitrary land coastlines (N/S/E/W coasts, concave bays, islands): exact zero normal flux (d_psi/dn = 0)
            - Open-ocean domain borders (where edge pixel is wet): Dirichlet reservoir connection (psi_ext = 0)
        Pre-factorizing once per DomainPatch solves 186 hourly slices simultaneously in ~40ms.
    """

    h_res, w_res = topo_grid.shape
    n_cells = h_res*w_res
    wet = topo_grid < 0.0
    H0 = np.where(wet, np.clip(-topo_grid, 5.0, None), 0.0).astype(np.float64)
    dx_1d = np.broadcast_to(np.asarray(dx_row_m, dtype = np.float64).reshape(h_res), (h_res,))
    dy_val = float(dy_m)

    idx_grid = np.arange(n_cells, dtype = np.int32).reshape(h_res, w_res)

    rows = []
    cols = []
    vals = []
    diag = np.zeros(n_cells, dtype = np.float64)

    # Dry cells get identity diagonal (psi = 0 -> grad = 0)
    dry_flat = ~wet.ravel()
    diag[dry_flat] = 1.0

    # Small regularization handles isolated inland lakes/lagoons disconnected from open ocean borders
    wet_flat = wet.ravel()
    diag[wet_flat] = 1e-7

    # Zonal (East-West) interior wet-to-wet conductances: H_face / dx_i^2
    both_wet_x = wet[:, :-1] & wet[:, 1:]
    if np.any(both_wet_x):
        iy, ix = np.nonzero(both_wet_x)
        h_face_x = 0.5*(H0[iy, ix] + H0[iy, ix + 1])
        cond_x = h_face_x/(dx_1d[iy]**2)
        u_idx = idx_grid[iy, ix]
        v_idx = idx_grid[iy, ix + 1]

        np.add.at(diag, u_idx, cond_x)
        np.add.at(diag, v_idx, cond_x)
        rows.extend([u_idx, v_idx])
        cols.extend([v_idx, u_idx])
        vals.extend([-cond_x, -cond_x])

    # Meridional (South-North) interior wet-to-wet conductances: H_face / dy^2
    both_wet_y = wet[:-1, :] & wet[1:, :]
    if np.any(both_wet_y):
        iy, ix = np.nonzero(both_wet_y)
        h_face_y = 0.5*(H0[iy, ix] + H0[iy + 1, ix])
        cond_y = h_face_y/(dy_val**2)
        u_idx = idx_grid[iy, ix]
        v_idx = idx_grid[iy + 1, ix]

        np.add.at(diag, u_idx, cond_y)
        np.add.at(diag, v_idx, cond_y)
        rows.extend([u_idx, v_idx])
        cols.extend([v_idx, u_idx])
        vals.extend([-cond_y, -cond_y])

    # Open-ocean exterior reservoir connections along the 4 outer edges of the patch (psi_ext = 0 across half-cell distance)
    for edge_slice_y, edge_slice_x, spacing_arr in (
        (slice(None), 0, dx_1d),
        (slice(None), w_res - 1, dx_1d),
        (0, slice(None), np.full(w_res, dy_val)),
        (h_res - 1, slice(None), np.full(w_res, dy_val)),
    ):
        edge_wet = wet[edge_slice_y, edge_slice_x]
        if np.any(edge_wet):
            edge_indices = idx_grid[edge_slice_y, edge_slice_x][edge_wet]
            edge_H = H0[edge_slice_y, edge_slice_x][edge_wet]
            edge_sp = spacing_arr[edge_wet]
            np.add.at(diag, edge_indices, edge_H/(edge_sp**2))

    rows.append(np.arange(n_cells, dtype = np.int32))
    cols.append(np.arange(n_cells, dtype = np.int32))
    vals.append(diag)

    row_arr = np.concatenate(rows)
    col_arr = np.concatenate(cols)
    val_arr = np.concatenate(vals)

    mat_csc = sparse.csc_matrix((val_arr, (row_arr, col_arr)), shape = (n_cells, n_cells))

    return splu(mat_csc)


def synthesize_global_velocities(
    grid_h: np.ndarray,
    topo_grid: np.ndarray,
    wind_u: np.ndarray,
    wind_v: np.ndarray,
    msl_pa: np.ndarray,
    patch: DomainPatch,
    dt: float = 3600.0,
    poisson_lu = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
        Coastline- & hemisphere-agnostic barotropic current solver combining:
        1. Mass-conserving elliptic continuity transport u_cont = +grad(psi) around arbitrary N/S/E/W coastlines & islands.
        2. Dual-hemisphere Coriolis + wind stress + surface slope + inverted-barometer pressure gradient momentum balance.
    """

    num_t, h_res, w_res = grid_h.shape
    dx_row_m, dy_m = patch.metric_spacings_m()
    f_cor = patch.coriolis_f()[None, :, :] # (1, H, 1): >0 in NH, <0 in SH, 0 at Equator
    dx_3d = dx_row_m[None, :, :]

    wet_2d = topo_grid < 0.0
    wet = wet_2d[None, :, :].astype(np.float32)
    H = np.clip(grid_h - topo_grid[None, :, :], 5.0, None).astype(np.float32)

    if poisson_lu is None:
        poisson_lu = build_poisson_continuity_solver(topo_grid, dx_row_m, dy_m)

    # Smooth Delaunay facet transitions slightly prior to time/space differentiation
    # Never use elevations after the forecast origin to infer its initial currents.
    h_smooth = gaussian_filter(grid_h.astype(np.float32), sigma=(0, 1.5, 1.5))
    dzeta_dt = np.diff(h_smooth, axis=0, prepend=h_smooth[:1]) / dt

    dzeta_dy = np.gradient(h_smooth, dy_m, axis = 1)
    # Row-wise spherical zonal derivative (1 / dx(lat)) * d/di_x
    dzeta_dx = np.gradient(h_smooth, 1.0, axis = 2)/dx_3d

    # 1. Solve -div(H0 * grad(psi)) = dzeta_dt for all T steps in one vectorized back-substitution: shape (N_cells, T)
    rhs = (dzeta_dt*wet).reshape(num_t, -1).T.astype(np.float64)
    psi_all = poisson_lu.solve(rhs).T.reshape(num_t, h_res, w_res).astype(np.float32)

    # Compute zero-normal-flux interior differences of psi across wet-to-wet faces
    u_cont = np.zeros_like(psi_all)
    v_cont = np.zeros_like(psi_all)

    wet_pair_x = wet_2d[:, :-1] & wet_2d[:, 1:]
    face_u = np.where(wet_pair_x[None, :, :], (psi_all[:, :, 1:] - psi_all[:, :, :-1])/dx_row_m[None, :, :], 0.0)
    u_cont[:, :, :-1] += 0.5*face_u
    u_cont[:, :, 1:] += 0.5*face_u
    # Double weight on interior pixels that have two faces, single on coastal boundary faces; open outer edges use psi_ext = 0
    u_cont[:, :, 0] = np.where(wet_2d[:, 0][None, :], (psi_all[:, :, 1] + psi_all[:, :, 0])/(2.0*dx_row_m[None, :, 0]), 0.0)
    u_cont[:, :, -1] = np.where(wet_2d[:, -1][None, :], (-psi_all[:, :, -1] - psi_all[:, :, -2])/(2.0*dx_row_m[None, :, 0]), 0.0)

    wet_pair_y = wet_2d[:-1, :] & wet_2d[1:, :]
    face_v = np.where(wet_pair_y[None, :, :], (psi_all[:, 1:, :] - psi_all[:, :-1, :])/dy_m, 0.0)
    v_cont[:, :-1, :] += 0.5*face_v
    v_cont[:, 1:, :] += 0.5*face_v
    v_cont[:, 0, :] = np.where(wet_2d[0, :][None, :], (psi_all[:, 1, :] + psi_all[:, 0, :])/(2.0*dy_m), 0.0)
    v_cont[:, -1, :] = np.where(wet_2d[-1, :][None, :], (-psi_all[:, -1, :] - psi_all[:, -2, :])/(2.0*dy_m), 0.0)

    # 2. Coupled 2x2 Coriolis + Hurricane Wind Drag + Surface Slope + Inverted-Barometer Pressure Gradient Balance:
    #    [ r  -f ] [ u_mom ] = [ Fx ]
    #    [ f   r ] [ v_mom ]   [ Fy ]
    wind_mag = np.sqrt(wind_u**2 + wind_v**2 + 1e-6)
    cd = np.clip(0.00049 + 0.000065*wind_mag, 0.0012, 0.0025)
    H_ekman = np.clip(H, 5.0, 50.0)
    wind_accel_x = (RHO_AIR*cd*wind_u*wind_mag)/(RHO_WATER*H_ekman)
    wind_accel_y = (RHO_AIR*cd*wind_v*wind_mag)/(RHO_WATER*H_ekman)

    p_smooth = gaussian_filter(msl_pa.astype(np.float32), sigma = (0.0, 1.5, 1.5))
    dp_dy = np.gradient(p_smooth, dy_m, axis = 1)
    dp_dx = np.gradient(p_smooth, 1.0, axis = 2)/dx_3d

    # Depth-varying linearized Manning friction + eddy damping: stronger on shallow shelves, Ekman/geostrophic in deeper water
    r_ekman = 8.0e-5 + (GRAVITY*(0.02**2)*0.5)/(H**(4.0/3.0))
    det_ek = (r_ekman**2) + (f_cor**2)
    u_wind_ek = (r_ekman*wind_accel_x + f_cor*wind_accel_y)/det_ek
    v_wind_ek = (r_ekman*wind_accel_y - f_cor*wind_accel_x)/det_ek

    fx_baro = -GRAVITY*dzeta_dx - (dp_dx/RHO_WATER)
    fy_baro = -GRAVITY*dzeta_dy - (dp_dy/RHO_WATER)
    r_baro = 8.0e-4
    det_baro = (r_baro**2) + (f_cor**2)
    u_baro = (r_baro*fx_baro + f_cor*fy_baro)/det_baro
    v_baro = (r_baro*fy_baro - f_cor*fx_baro)/det_baro

    u_syn = np.clip(u_cont + 0.6*u_wind_ek + 0.4*u_baro, -MAX_VEL, MAX_VEL)*wet
    v_syn = np.clip(v_cont + 0.6*v_wind_ek + 0.4*v_baro, -MAX_VEL, MAX_VEL)*wet

    return u_syn.astype(np.float32), v_syn.astype(np.float32)


def check_hourly(times):
    times = np.asarray(times)
    if (not np.issubdtype(times.dtype, np.datetime64) or not len(times)
            or np.isnat(times).any() or not np.all(np.diff(times) == np.timedelta64(1, 'h'))):
        raise ValueError('Expected unique increasing hourly timestamps')


class TensorInterpolator:

    """
        Converts 1D unstructured global ADCIRC node dumps into relocatable 256x256 spherical training tensors fused with per-patch topo-bathymetry,
        10m wind vectors, & mean sea-level pressure.
    """

    def __init__(self, resolution: int = GRID_RES, allow_synthetic_topo: bool = False):
        self.resolution = resolution
        self.allow_synthetic_topo = allow_synthetic_topo
        self._topo_cache: dict[DomainPatch, np.ndarray] = {}
        self._synthetic_patches = set()
        self._poisson_cache: dict[DomainPatch, object] = {}

    def _sample_geotiff_to_patch(self, tif_path: Path, patch: DomainPatch) -> np.ndarray:
        lat_1d, lon_1d = patch.grid_1d()

        with rioxarray.open_rasterio(tif_path, masked = True) as da:
            da_sq = da.squeeze()

            if da_sq.rio.crs and da_sq.rio.crs.to_epsg() != 4326:
                da_sq = da_sq.rio.reproject('EPSG:4326')

            da_wrapped = da_sq.assign_coords(x = patch.wrap_lon(da_sq['x'].values)).sortby('x').sortby('y')
            sampled = da_wrapped.interp(x = lon_1d, y = lat_1d, method = 'linear')

            return sampled.values.astype(np.float32)

    def get_patch_topo_grid(self, patch: DomainPatch) -> np.ndarray:
        """Loads & caches the unified 256x256 topo-bathymetry grid for any global DomainPatch."""

        if patch in self._topo_cache:

            return self._topo_cache[patch]

        lat_1d, lon_1d = patch.grid_1d()

        # 1. Preferred per-patch NetCDF caches written by GEEDataFetcher or NOAA ERDDAP
        for nc_candidate in (RAW_DIR/f'topo_{patch.patch_id}.nc', RAW_DIR/f'etopo2022_{patch.patch_id}.nc'):
            if nc_candidate.exists():
                logging.info(f"[{patch.patch_id}] Loading cached global topo mesh from {nc_candidate.name}...")
                with xr.open_dataset(nc_candidate, engine = 'h5netcdf') as tds:
                    da = tds['topo'].transpose('y','x')
                    da = da.assign_coords(x=patch.wrap_lon(da.x.values)).sortby('x').sortby('y')
                    if not (np.array_equal(da.x.values, lon_1d) and np.array_equal(da.y.values, lat_1d)):
                        da = da.interp(x=lon_1d, y=lat_1d, method='linear')
                    if not np.isfinite(da.values).all():
                        raise ValueError('Incomplete topography coverage')
                    topo = da.values.astype(np.float32)
                    if tds.attrs.get('topo_is_synthetic'):
                        self._synthetic_patches.add(patch)

                self._topo_cache[patch] = topo

                return topo

        # 2. Per-patch GeoTIFFs (land_{patch_id}.tif + bathy_{patch_id}.tif) or legacy Odisha GeoTIFFs
        bathy_candidates = [RAW_DIR/f'bathy_{patch.patch_id}.tif']
        land_candidates = [RAW_DIR/f'land_{patch.patch_id}.tif']
        if patch.patch_id == 'odisha_ind':
            bathy_candidates.append(RAW_DIR/'bathymetry_bay_of_bengal.tif')
            land_candidates.append(RAW_DIR/'srtm_puri.tif')

        bathy_tif = next((p for p in bathy_candidates if p.exists()), None)
        land_tif = next((p for p in land_candidates if p.exists()), None)

        if bathy_tif is not None:
            logging.info(f"[{patch.patch_id}] Sampling ocean bathymetry from {bathy_tif.name}...")
            topo = np.nan_to_num(self._sample_geotiff_to_patch(bathy_tif, patch), nan = 0.0)

            if land_tif is not None:
                logging.info(f"[{patch.patch_id}] Overlaying terrestrial topography from {land_tif.name}...")
                land = self._sample_geotiff_to_patch(land_tif, patch)
                valid_land = (~np.isnan(land)) & (land > 0.0)
                topo[valid_land] = land[valid_land]

            topo = topo.astype(np.float32)
            self._topo_cache[patch] = topo

            return topo

        premerged_tif = PROCESSED_DIR/f'{patch.patch_id}_unified_mesh.tif'
        if premerged_tif.exists():
            topo = np.nan_to_num(self._sample_geotiff_to_patch(premerged_tif, patch), nan = 0.0).astype(np.float32)
            self._topo_cache[patch] = topo

            return topo

        # 3. Attempt on-demand global topo download (GEE or ERDDAP) if network is available
        try:
            from ingestion.gee_ingestion import GEEDataFetcher
            nc_built = GEEDataFetcher().ensure_patch_topography(patch)
            with xr.open_dataset(nc_built, engine = 'h5netcdf') as tds:
                topo = np.nan_to_num(tds['topo'].values, nan = 0.0).astype(np.float32)

            self._topo_cache[patch] = topo

            return topo
        except Exception as fetch_err:
            if not self.allow_synthetic_topo:
                raise FileNotFoundError(
                    f"Missing topo-bathymetry for patch '{patch.patch_id}' ({patch.center_lat}, {patch.center_lon}) & auto-fetch failed: {fetch_err}. "
                    f"Run gee_ingestion.py first."
                )

            logging.warning(f"[{patch.patch_id}] Using generic analytical shelf topo (allow_synthetic_topo = True).")
            self._synthetic_patches.add(patch)
            _, grid_lat = patch.meshgrid()
            norm_y = (grid_lat - patch.lat_min)/max(patch.lat_max - patch.lat_min, 1e-4)
            topo = (-1500.0*(1.0 - norm_y) + 25.0*norm_y).astype(np.float32)
            self._topo_cache[patch] = topo

            return topo

    def _get_poisson_lu(self, patch: DomainPatch, topo_grid: np.ndarray):
        if patch not in self._poisson_cache:
            dx_row_m, dy_m = patch.metric_spacings_m()
            self._poisson_cache[patch] = build_poisson_continuity_solver(topo_grid, dx_row_m, dy_m)

        return self._poisson_cache[patch]

    def _load_meteo_forcing_with_provenance(
        self, event_tag: str, patch: DomainPatch, num_timesteps: int, target_times=None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """
            Loads processed ERA5/GFS wind & sea-level pressure cubes (meteo_{tag}.nc or legacy wind_{tag}.nc),
            aligning coordinates onto patch.grid_1d() via bilinear interpolation whenever coordinates differ by >1e-4 deg.
        """

        shape = (num_timesteps, patch.resolution, patch.resolution)
        lat_1d, lon_1d = patch.grid_1d()
        candidates = [
            PROCESSED_DIR/f'meteo_{event_tag}.nc',
            PROCESSED_DIR/f'wind_{event_tag}.nc',
        ]
        for part in event_tag.split('_'):
            if len(part) == 8 and part.isdigit():
                candidates.append(PROCESSED_DIR/f'meteo_{part}.nc')
                candidates.append(PROCESSED_DIR/f'wind_{part}.nc')

        for meteo_path in candidates:
            if meteo_path.exists():
                with xr.open_dataset(meteo_path, engine = 'h5netcdf') as mds:
                    if not {'wind_u', 'wind_v'} <= set(mds.data_vars):
                        raise ValueError(f'{meteo_path}: missing wind component')
                    has_msl = 'msl' in mds.data_vars
                    ds_sub = mds[['wind_u', 'wind_v', 'msl']] if has_msl else mds[['wind_u', 'wind_v']]

                    x_coord = next((c for c in ('x', 'lon', 'longitude') if c in ds_sub.coords), None)
                    y_coord = next((c for c in ('y', 'lat', 'latitude') if c in ds_sub.coords), None)
                    was_regridded = False
                    max_dx_deg = 0.0
                    max_dy_deg = 0.0

                    if not x_coord or not y_coord or 'time' not in ds_sub.coords:
                        raise ValueError(f'{meteo_path}: missing spatial or time coordinates')
                    times = ds_sub.time.values
                    check_hourly(times)
                    if target_times is not None:
                        check_hourly(target_times)
                        if len(target_times) != num_timesteps or not np.isin(target_times, times).all():
                            raise ValueError('Missing exact forcing timestamps')
                        ds_sub = ds_sub.sel(time=target_times)
                    elif len(times) != num_timesteps:
                        raise ValueError('Forcing length mismatch, supply target_times')
                    sx = patch.wrap_lon(ds_sub[x_coord].values)
                    sy = ds_sub[y_coord].values.astype(np.float64)
                    for axis in (sx, sy):
                        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                                or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))):
                            raise ValueError('Expected monotonic rectilinear lon/lat')
                    ds_sub = ds_sub.assign_coords({x_coord: sx}).sortby(x_coord).sortby(y_coord)
                    ds_sub = ds_sub.transpose('time', y_coord, x_coord)
                    if len(sx) == len(lon_1d) and len(sy) == len(lat_1d):
                        max_dx_deg = float(np.max(np.abs(np.sort(sx) - lon_1d)))
                        max_dy_deg = float(np.max(np.abs(np.sort(sy) - lat_1d)))
                        was_regridded = max(max_dx_deg, max_dy_deg) > 1e-4
                    else:
                        was_regridded = True
                    for var in ds_sub.data_vars:
                        if not np.isfinite(ds_sub[var].values).all():
                            raise ValueError(f'Nonfinite forcing in {var}')
                    if was_regridded:
                        ds_sub = ds_sub.interp({x_coord: lon_1d, y_coord: lat_1d}, method='linear')
                    if any(not np.isfinite(ds_sub[v].values).all() for v in ds_sub.data_vars):
                        raise ValueError('Target grid outside forcing coverage')
                    units = {v: ds_sub[v].attrs.get('units', '').lower().replace(' ', '') for v in ds_sub.data_vars}
                    for var in ('wind_u', 'wind_v'):
                        if units[var] not in ('', 'm/s', 'ms-1', 'ms**-1', 'ms^-1'):
                            raise ValueError(f'Unsupported wind units for {var}')
                    wu = ds_sub['wind_u'].values.astype(np.float32)
                    wv = ds_sub['wind_v'].values.astype(np.float32)
                    if has_msl:
                        msl = ds_sub['msl'].values.astype(np.float32)
                        if units['msl'] in ('hpa', 'mbar', 'mb'):
                            msl *= 100
                        elif units['msl'] not in ('', 'pa'):
                            raise ValueError('Unsupported pressure units')
                        if np.any((msl < 50000) | (msl > 120000)):
                            raise ValueError('Invalid sea level pressure in Pa')
                        msl_is_fallback = bool(np.allclose(msl, STD_ATM_PA, atol=1e-2, rtol=0))
                    else:
                        msl = np.full(wu.shape, STD_ATM_PA, dtype=np.float32)
                        msl_is_fallback = True

                    logging.info(
                        f"[{event_tag}] Fused meteo forcing from {meteo_path.name} "
                        f"(has_msl = {has_msl}, regridded = {was_regridded}, dx = {max_dx_deg:.5f}, dy = {max_dy_deg:.5f})"
                    )

                    return wu, wv, msl, {
                        'meteo_source_file': meteo_path.name,
                        'weather_source': str(mds.attrs.get('weather_source', 'unknown')),
                        'weather_cycle_utc': str(mds.attrs.get('weather_cycle_utc', 'unknown')),
                        'forcing_units_declared': int(all(units.values())),
                        'has_measured_msl': has_msl and (not msl_is_fallback),
                        'msl_is_fallback_constant': msl_is_fallback,
                        'meteo_was_regridded': was_regridded,
                        'source_max_dx_deg': round(max_dx_deg, 5),
                        'source_max_dy_deg': round(max_dy_deg, 5),
                        'wind_is_zero_fallback': False,
                    }

        logging.warning(f"[{event_tag}] No meteo cube found in {PROCESSED_DIR}; defaulting to calm wind & 1013.25 hPa.")

        return (
            np.zeros(shape, dtype = np.float32),
            np.zeros(shape, dtype = np.float32),
            np.full(shape, STD_ATM_PA, dtype = np.float32),
            {
                'meteo_source_file': 'none',
                'has_measured_msl': False,
                'msl_is_fallback_constant': True,
                'meteo_was_regridded': False,
                'source_max_dx_deg': 0.0,
                'source_max_dy_deg': 0.0,
                'wind_is_zero_fallback': True,
            },
        )

    def _load_meteo_forcing(self, event_tag: str, patch: DomainPatch, num_timesteps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Backward-compatible 3-tuple wrapper around _load_meteo_forcing_with_provenance."""

        wu, wv, msl, _ = self._load_meteo_forcing_with_provenance(event_tag, patch, num_timesteps)

        return wu, wv, msl

    def interpolate_file(self, raw_path: Path, out_path: Path, event_tag: str):
        logging.info(f"Interpolating {raw_path.name} -> {out_path.name}...")

        with xr.open_dataset(raw_path, engine = 'h5netcdf') as ds:
            if 'time' not in ds.dims:
                raise KeyError(f"{raw_path} lacks a 'time' dim.")

            patch = DomainPatch.from_dataset(ds)
            if patch.resolution != self.resolution:
                patch = DomainPatch(
                    patch_id = patch.patch_id,
                    center_lat = patch.center_lat,
                    center_lon = patch.center_lon,
                    span_deg = patch.span_deg,
                    resolution = self.resolution
                )

            lat_1d, lon_1d = patch.grid_1d()
            grid_lon, grid_lat = patch.meshgrid()
            topo_grid = self.get_patch_topo_grid(patch)

            # Legacy regional cubes lack unit attributes. Never silently relabel
            # a declared incompatible field or interpret a transposed node axis.
            expected = {'x': 'degrees_east', 'y': 'degrees_north', 'zeta': 'm',
                        'zeta_htp': 'm', 'zeta_swl': 'm', 'u-vel': 'm s-1', 'v-vel': 'm s-1'}
            for name, unit in expected.items():
                if name not in ds:
                    continue
                dims = ('node',) if name in ('x', 'y') else ('time', 'node')
                if ds[name].dims != dims or ds[name].attrs.get('units', unit) != unit:
                    raise ValueError(f'Unexpected dimensions or units for {name}')
            if not np.isfinite(ds.x.values).all() or not np.isfinite(ds.y.values).all():
                raise ValueError('Missing ADCIRC coordinates')
            raw_x = patch.wrap_lon(ds['x'].values)
            raw_y = ds['y'].values
            time_steps = ds['time'].values
            check_hourly(time_steps)
            num_t = len(time_steps)

            buf = 0.35
            mask = (
                (raw_x >= patch.lon_min - buf)
                & (raw_x <= patch.lon_max + buf)
                & (raw_y >= patch.lat_min - buf)
                & (raw_y <= patch.lat_max + buf)
            )

            zeta_raw = ds['zeta'].values[:, mask].astype(np.float32)
            zeta_raw = np.where(np.abs(zeta_raw) > 50.0, np.nan, zeta_raw)
            pts_x, pts_y = raw_x[mask], raw_y[mask]
            # Do not use future availability to select mesh nodes or silently fit zero elevations.
            if not np.isfinite(zeta_raw).all():
                raise ValueError('Missing/dry ADCIRC elevations require a time-specific wet mesh')
            zeta_all = zeta_raw

            def node_field(name, limit):
                arr = ds[name].values[:, mask].astype(np.float32)
                if not np.isfinite(arr).all() or np.any(np.abs(arr) > limit):
                    raise ValueError(f'Invalid or incomplete ADCIRC field {name}')
                return arr

            if ('u-vel' in ds) != ('v-vel' in ds):
                raise ValueError('Incomplete velocity pair')
            u_all = node_field('u-vel', 25) if 'u-vel' in ds else np.zeros_like(zeta_all)
            v_all = node_field('v-vel', 25) if 'v-vel' in ds else np.zeros_like(zeta_all)
            htp_all = node_field('zeta_htp', 50) if 'zeta_htp' in ds else None
            swl_all = node_field('zeta_swl', 50) if 'zeta_swl' in ds else None

            if len(pts_x) < 80:
                raise ValueError(f"Too few regional nodes ({len(pts_x)}) inside patch {patch.patch_id}.")

            zeta_clean = np.nan_to_num(zeta_all, nan = 0.0)

            pts = np.column_stack((pts_x, pts_y))
            tri = Delaunay(pts)

            node_channels = [zeta_clean.T, u_all.T, v_all.T]
            if htp_all is not None:
                node_channels.append(htp_all.T)
            if swl_all is not None:
                node_channels.append(swl_all.T)

            stacked_node_vals = np.stack(node_channels, axis = 1)
            interpolator = LinearNDInterpolator(tri, stacked_node_vals, fill_value = np.nan)
            raw_interp = interpolator(grid_lon, grid_lat)

            hull_ocean_gaps = np.isnan(raw_interp[:, :, 0, 0]) & (topo_grid < 0.0)
            if np.any(hull_ocean_gaps):
                nearest_interp = NearestNDInterpolator(pts, stacked_node_vals)
                raw_interp[hull_ocean_gaps] = nearest_interp(grid_lon[hull_ocean_gaps], grid_lat[hull_ocean_gaps])

            interp_grid = np.nan_to_num(raw_interp, nan = 0.0).astype(np.float32)
            interp_grid[topo_grid >= 0.0] = 0.0
            unpacked = np.transpose(interp_grid, (2, 3, 0, 1))
            grid_h_arr, grid_u_arr, grid_v_arr = unpacked[0], unpacked[1], unpacked[2]
            grid_h_arr = np.where(topo_grid[None, :, :] < 0.0, np.maximum(grid_h_arr, topo_grid[None, :, :]), 0.0).astype(np.float32)

            idx_extra = 3
            grid_htp_arr = unpacked[idx_extra] if htp_all is not None else None
            if htp_all is not None:
                idx_extra += 1
            grid_swl_arr = unpacked[idx_extra] if swl_all is not None else None

            wind_u_arr, wind_v_arr, msl_arr, meteo_meta = self._load_meteo_forcing_with_provenance(event_tag, patch, num_t, target_times=time_steps)

            velocity_is_synthetic = False
            if np.allclose(grid_u_arr, 0.0, atol = 1e-5) and np.allclose(grid_v_arr, 0.0, atol = 1e-5):
                velocity_is_synthetic = True
                logging.info(f"[{event_tag} | {patch.patch_id} | {patch.hemisphere}] Solving global Poisson+Ekman barotropic currents...")
                dt_sec = float((time_steps[1] - time_steps[0])/np.timedelta64(1, 's')) if num_t >= 2 else 3600.0
                dt_sec = max(dt_sec, 60.0)
                poisson_lu = self._get_poisson_lu(patch, topo_grid)
                grid_u_arr, grid_v_arr = synthesize_global_velocities(
                    grid_h = grid_h_arr,
                    topo_grid = topo_grid,
                    wind_u = wind_u_arr,
                    wind_v = wind_v_arr,
                    msl_pa = msl_arr,
                    patch = patch,
                    dt = dt_sec,
                    poisson_lu = poisson_lu
                )

            attrs = dict(ds.attrs) if ds.attrs else {}
            attrs.update(patch.to_attrs())
            attrs.update({
                'elevation_datum': ds.attrs.get('elevation_datum', 'unknown'),
                'nearest_ocean_cells': int(hull_ocean_gaps.sum()),
                'wind_is_zero_fallback': int(meteo_meta['wind_is_zero_fallback']),
                'weather_source': meteo_meta.get('weather_source', 'unknown'),
                'weather_cycle_utc': meteo_meta.get('weather_cycle_utc', 'unknown'),
                'forcing_units_declared': meteo_meta.get('forcing_units_declared', 0),
                'velocity_method': 'synthetic_backward_difference' if velocity_is_synthetic else 'source',
                'topo_is_synthetic': int(patch in self._synthetic_patches),
                'velocity_is_synthetic_fallback': int(velocity_is_synthetic),
                'msl_is_fallback_constant': int(meteo_meta['msl_is_fallback_constant']),
                'meteo_was_regridded': int(meteo_meta['meteo_was_regridded']),
                'meteo_source_file': str(meteo_meta['meteo_source_file']),
            })

            data_vars = {
                'topo': (['y', 'x'], topo_grid),
                'surge_h': (['time', 'y', 'x'], grid_h_arr),
                'surge_u': (['time', 'y', 'x'], grid_u_arr),
                'surge_v': (['time', 'y', 'x'], grid_v_arr),
                'wind_u': (['time', 'y', 'x'], wind_u_arr),
                'wind_v': (['time', 'y', 'x'], wind_v_arr),
                'msl': (['time', 'y', 'x'], msl_arr),
            }
            if grid_htp_arr is not None:
                data_vars['tide_htp'] = (['time', 'y', 'x'], grid_htp_arr)
            if grid_swl_arr is not None:
                data_vars['surge_residual_h'] = (['time', 'y', 'x'], grid_swl_arr)

            processed_ds = xr.Dataset(
                data_vars,
                coords = {'time': time_steps, 'y': (['y'], lat_1d), 'x': (['x'], lon_1d)},
                attrs = attrs
            )

            for name in processed_ds.data_vars:
                processed_ds[name].attrs['units'] = ('Pa' if name == 'msl' else
                    'm s-1' if name in ('wind_u', 'wind_v', 'surge_u', 'surge_v') else 'm')
            processed_ds.x.attrs['units'] = 'degrees_east'
            processed_ds.y.attrs['units'] = 'degrees_north'
            out_path.parent.mkdir(parents = True, exist_ok = True)
            processed_ds.to_netcdf(out_path, engine = 'h5netcdf', encoding = {v: NC_COMP for v in processed_ds.data_vars})

            logging.info(f"Saved complete global training tensor ({num_t} steps, {patch.patch_id}): {out_path.name}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = "Interpolates unstructured global ADCIRC dumps onto relocatable 256x256 spherical patches.")
    parser.add_argument('--overwrite', action = 'store_true', help = "Rebuild existing structured_surge_*.nc tensors.")
    parser.add_argument('--allow-synthetic-topo', action = 'store_true', help = "Allow synthetic shelf topo fallback when offline.")
    args = parser.parse_args()

    raw_files = sorted(UNSTRUCTURED_DIR.glob('unstructured_surge_*.nc'))

    if not raw_files:
        logging.error(f"No unstructured files found in {UNSTRUCTURED_DIR}. Run batch_orchestrator.py first.")
        sys.exit(1)

    interpolator = TensorInterpolator(resolution = GRID_RES, allow_synthetic_topo = args.allow_synthetic_topo)

    for raw_file in raw_files:
        event_tag = raw_file.stem.replace('unstructured_surge_', '')
        out_file = TRAINING_TENSORS_DIR/f'structured_surge_{event_tag}.nc'

        if out_file.exists() and not args.overwrite:
            logging.info(f"Skipping {out_file.name} (already exists; pass --overwrite to rebuild).")
            continue

        try:
            interpolator.interpolate_file(raw_file, out_file, event_tag)
        except Exception as e:
            logging.error(f"Failed to interpolate {raw_file.name}: {e}")
