# surge_dataset.py


from collections import OrderedDict
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

import numpy as np
import xarray as xr

import logging, math, sys, torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import (
    DEFAULT_PATCH,
    SUBSTEPS_PER_HOUR,
    MAX_PRESSURE_DEFICIT,
    MAX_TOPO,
    MAX_WIND,
    STD_ATM_PA,
    TRAINING_TENSORS_DIR,
    DomainPatch,
)


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


from models.harmonics import TIDAL_CONSTITUENTS, MIN_HISTORY_HOURS, origin_coefficients

J2000_EPOCH = np.datetime64('2000-01-01T00:00:00')


def build_static_geo_np(topo: np.ndarray, patch: DomainPatch) -> np.ndarray:
    """
        Constructs the 5-channel static spatial conditioning array (5, H, W) for any DomainPatch on Earth:
            [0]: topo_m (unscaled elevation in meters: < 0 ocean, >= 0 land)
            [1]: sin(lat) = f / (2*Omega) in [-1, 1] (encodes hemisphere Coriolis sign & magnitude)
            [2]: cos(lat) = dx(lat) / dx_eq in [0, 1] (encodes spherical meridian convergence)
            [3]: sin(lon) in [-1, 1] (antimeridian-continuous longitude sine)
            [4]: cos(lon) in [-1, 1] (antimeridian-continuous longitude cosine)
    """

    grid_lon, grid_lat = patch.meshgrid()
    lat_rad = np.deg2rad(grid_lat)
    lon_rad = np.deg2rad(grid_lon)

    return np.stack(
        [
            topo.astype(np.float32),
            np.sin(lat_rad).astype(np.float32),
            np.cos(lat_rad).astype(np.float32),
            np.sin(lon_rad).astype(np.float32),
            np.cos(lon_rad).astype(np.float32),
        ],
        axis = 0
    )


def build_forcing_seq(static_geo: torch.Tensor, meteo_t0: torch.Tensor, meteo_t1: torch.Tensor, t0_hr, sub_steps_per_hr: int = SUBSTEPS_PER_HOUR) -> torch.Tensor:
    """
        Builds scaled (Batch, sub_steps, 16, H, W) global forcing sequence:
            [0]    : bathy_scaled (topo / MAX_TOPO)
            [1..2] : wind_u_scaled, wind_v_scaled (wind / MAX_WIND)
            [3]    : pressure_deficit_scaled ((101325 - msl) / MAX_PRESSURE_DEFICIT)
            [4..7] : sin_lat, cos_lat, sin_lon, cos_lon
            [8..15]: 8x longitudinally-phased astronomical tidal harmonics sin/cos(2*pi*t/P_k + m_k*lon_rad)
    """

    device = static_geo.device
    b, geo_c, h, w = static_geo.shape

    # Backward compatibility if a caller passes 1-channel static_bathy instead of 5-channel static_geo
    if geo_c == 1:
        default_geo = torch.from_numpy(build_static_geo_np(np.zeros((h, w), dtype = np.float32), DEFAULT_PATCH)[1:]).to(device)
        coords_4ch = default_geo.unsqueeze(0).expand(b, 4, h, w)
        bathy_scaled = static_geo/MAX_TOPO
    else:
        bathy_scaled = static_geo[:, 0:1]/MAX_TOPO
        coords_4ch = static_geo[:, 1:5]

    # Recover wrapped pixel longitude in radians [-pi, pi] smoothly across +/-180 antimeridian
    lon_rad = torch.atan2(coords_4ch[:, 2:3], coords_4ch[:, 3:4]).to(torch.float64)

    # Backward compatibility if meteo_t0/t1 only has 2 channels (wind_u, wind_v without pressure deficit)
    if meteo_t0.size(1) == 2:
        zero_p = torch.zeros((b, 1, h, w), dtype = meteo_t0.dtype, device = device)
        meteo_t0 = torch.cat([meteo_t0, zero_p], dim = 1)
        meteo_t1 = torch.cat([meteo_t1, zero_p], dim = 1)

    meteo_scale = torch.tensor([MAX_WIND, MAX_WIND, MAX_PRESSURE_DEFICIT], dtype = meteo_t0.dtype, device = device).view(1, 3, 1, 1)

    if not torch.is_tensor(t0_hr):
        t0_hr = torch.tensor([t0_hr], dtype = torch.float64, device = device)
    else:
        t0_hr = t0_hr.to(device = device, dtype = torch.float64)

    if t0_hr.ndim == 0:
        t0_hr = t0_hr.unsqueeze(0)
    if t0_hr.size(0) == 1 and b > 1:
        t0_hr = t0_hr.expand(b)

    t0_view = t0_hr.view(b, 1, 1, 1)
    seq = []

    for step in range(1, sub_steps_per_hr + 1):
        alpha = step/sub_steps_per_hr
        curr_meteo_scaled = ((1.0 - alpha)*meteo_t0 + alpha*meteo_t1)/meteo_scale
        curr_t_hr = t0_view + alpha

        harmonics = []
        for period_hr, m_species in TIDAL_CONSTITUENTS:
            angle = ((2.0*math.pi*curr_t_hr)/period_hr) + (m_species*lon_rad)
            harmonics.append(torch.sin(angle).float())
            harmonics.append(torch.cos(angle).float())

        curr_forces = torch.cat([bathy_scaled, curr_meteo_scaled, coords_4ch] + harmonics, dim = 1)
        seq.append(curr_forces.unsqueeze(1))

    return torch.cat(seq, dim = 1)


class HydroDataset(Dataset):

    """
        Feeds multi-basin, dual-hemisphere multi-hour windows into the Autoregressive Pushforward PINN.
        Returns per-sample spherical spacings (dx_row_m, dy_m) alongside static_geo, meteo_seq, fluid_seq, & t_hrs_seq.
    """

    def __init__(self, tensor_dir = TRAINING_TENSORS_DIR, rollout_hrs: int = 12, tensor_paths = None, max_cached_storms: int = 4,
                 residual=False, matched_history=False):
        self.residual = residual
        first_origin = MIN_HISTORY_HOURS if residual or matched_history else 0
        self.tensor_paths = sorted(tensor_paths) if tensor_paths is not None else sorted(Path(tensor_dir).glob('structured*.nc'))
        self.rollout_hrs = rollout_hrs
        self.max_cached_storms = max_cached_storms
        self._storm_cache = OrderedDict()

        if not self.tensor_paths:
            raise FileNotFoundError(f"No training tensors found in {tensor_dir}.")

        self.samples = []

        for file_path in self.tensor_paths:
            with xr.open_dataset(file_path, engine = 'h5netcdf') as ds:
                if 'time' not in ds.dims:
                    logging.warning(f"Skipping {file_path}: No temporal dim found.")
                    continue

                time_steps = len(ds['time'])
                if not np.all(np.diff(ds.time.values) == np.timedelta64(1, 'h')):
                    raise ValueError(f'Non-hourly times in {file_path}')
                if time_steps <= first_origin + self.rollout_hrs:
                    raise ValueError(f'Insufficient history or horizon in {file_path}')
                for t_idx in range(first_origin, time_steps - self.rollout_hrs):
                    self.samples.append((file_path, t_idx))

        logging.info(f"Initialized global dataset: {len(self.tensor_paths)} simulation file(s) yielding {len(self.samples)} {self.rollout_hrs}h windows.")

    def _get_storm_arrs(self, file_path: Path):
        """Bounded LRU cache (max 4 storms) keeping local RAM usage compact during multi-basin training."""

        key = str(file_path)

        if key in self._storm_cache:
            self._storm_cache.move_to_end(key)

            return self._storm_cache[key]

        with xr.open_dataset(file_path, engine = 'h5netcdf') as ds:
            patch = DomainPatch.from_dataset(ds)
            topo = np.nan_to_num(ds['topo'].values, nan = 0.0).astype(np.float32)
            h_all = ds['surge_h'].values.astype(np.float32)
            if not np.isfinite(h_all[:, topo < 0]).all():
                raise ValueError(f'Missing ocean elevation in {file_path}')
            h_all = np.nan_to_num(h_all, nan=0.)
            u_all = np.nan_to_num(ds['surge_u'].values, nan = 0.0).astype(np.float32)
            v_all = np.nan_to_num(ds['surge_v'].values, nan = 0.0).astype(np.float32)
            wu_all = np.nan_to_num(ds['wind_u'].values, nan = 0.0).astype(np.float32)
            wv_all = np.nan_to_num(ds['wind_v'].values, nan = 0.0).astype(np.float32)

            if 'msl' in ds.data_vars:
                msl_all = np.nan_to_num(ds['msl'].values, nan = STD_ATM_PA).astype(np.float32)
                p_def_all = (STD_ATM_PA - msl_all).astype(np.float32)
            else:
                p_def_all = np.zeros_like(wu_all, dtype = np.float32)

            t_hrs_all = ((ds['time'].values - J2000_EPOCH)/np.timedelta64(1, 'h')).astype(np.float64)

        static_geo = build_static_geo_np(topo, patch) # (5, H, W)
        dx_row_m, dy_m = patch.metric_spacings_m()    # ((H, 1), float)
        dx_tensor_np = dx_row_m[None, :, :].astype(np.float32) # (1, H, 1)
        dy_tensor_np = np.array([[[dy_m]]], dtype = np.float32) # (1, 1, 1)

        storm_data = (
            static_geo,
            np.stack([wu_all, wv_all, p_def_all], axis = 1),
            np.stack([h_all, u_all, v_all], axis = 1),
            t_hrs_all,
            dx_tensor_np,
            dy_tensor_np,
        )
        self._storm_cache[key] = storm_data

        if len(self._storm_cache) > self.max_cached_storms:
            self._storm_cache.popitem(last = False)

        return storm_data

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, idx: int):
        file_path, t0 = self.samples[idx]
        t_end = t0 + self.rollout_hrs + 1

        static_geo, meteo_all, fluid_all, t_hrs_all, dx_np, dy_np = self._get_storm_arrs(file_path)

        sample = (
            torch.from_numpy(static_geo),
            torch.from_numpy(meteo_all[t0:t_end]),
            torch.from_numpy(fluid_all[t0:t_end]),
            torch.from_numpy(t_hrs_all[t0:t_end]),
            torch.from_numpy(dx_np),
            torch.from_numpy(dy_np),
        )
        if self.residual:
            return (*sample, origin_coefficients(t_hrs_all, fluid_all[:, 0], static_geo[0], t0))
        return sample


if __name__ == '__main__':
    dataset = HydroDataset(TRAINING_TENSORS_DIR)
    dataloader = DataLoader(dataset, batch_size = 2, shuffle = True)

    static_geo, meteo_seq, fluid_seq, t_hrs_seq, dx_row, dy_val = next(iter(dataloader))
    f_seq = build_forcing_seq(static_geo, meteo_seq[:, 0], meteo_seq[:, 1], t_hrs_seq[:, 0], sub_steps_per_hr = 12)

    logging.info(f"Static Geo: {static_geo.shape} | Meteo Seq: {meteo_seq.shape} | Forcing Seq: {f_seq.shape}")
    logging.info(f"Fluid Seq: {fluid_seq.shape} | dx_row: {dx_row.shape} | dy_val: {dy_val.shape}")
