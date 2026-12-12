# assimilation_pipeline.py


from pathlib import Path

import numpy as np
import xarray as xr

import argparse, logging, sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import NC_COMP, PROCESSED_DIR, RHO_AIR, STD_ATM_PA, DomainPatch


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


class GribProcessor:

    """
        Ingests raw GRIB2 or NetCDF meteorological forecast fields (GFS / ECMWF / ICON) & regrids (wind_u, wind_v, msl) onto any global DomainPatch.
    """

    def __init__(self, grib_path):
        self.grib_path = Path(grib_path)
        self.air_density = RHO_AIR

        if not self.grib_path.exists():
            raise FileNotFoundError(f"Meteorological forecast file not found at {self.grib_path}")

    def load_dataset(self) -> xr.Dataset:
        """Loads GRIB2 (via eccodes/cfgrib) or NetCDF meteorological datasets."""

        logging.info(f"Loading meteorological dataset from {self.grib_path}...")

        if self.grib_path.suffix.lower() in ('.nc', '.nc4', '.h5'):

            return xr.open_dataset(self.grib_path, engine = 'h5netcdf')

        try:

            return xr.open_dataset(self.grib_path, engine = 'cfgrib')
        except Exception as e:
            logging.error("Failed to decode GRIB2. Ensure eccodes is installed at the OS level.")
            raise e

    def calculate_wind_stress(self, ds: xr.Dataset) -> xr.Dataset:
        """Standardizes u10/v10/msl variable names & computes hurricane-capped Large & Pond surface wind stress."""

        logging.info("Calculating hurricane-capped wind stress & normalizing pressure fields...")

        u_name = next((k for k in ('u10', 'wind_u', '10u') if k in ds.data_vars), None)
        v_name = next((k for k in ('v10', 'wind_v', '10v') if k in ds.data_vars), None)
        if not u_name or not v_name:
            raise KeyError(f"Dataset lacks 10m wind components (expected u10/v10). Found: {list(ds.data_vars.keys())}")

        u_wind = ds[u_name].astype(np.float32)
        v_wind = ds[v_name].astype(np.float32)
        wind_speed = np.sqrt(u_wind**2 + v_wind**2)

        # Hurricane-capped Large & Pond (1981) / Powell (2003) drag coefficient
        cd = xr.where(wind_speed < 11.0, 0.0012, np.minimum(0.00049 + 0.000065*wind_speed, 0.0025))
        wind_stress = self.air_density*cd*(wind_speed**2)

        p_name = next((k for k in ('msl', 'prmsl', 'sp', 'mslet') if k in ds.data_vars), None)
        if p_name:
            msl_pa = ds[p_name].astype(np.float32)
            # Convert hPa -> Pa if source values are ~1000 instead of ~100000
            if float(msl_pa.mean()) < 2000.0:
                msl_pa = msl_pa*100.0
        else:
            msl_pa = xr.full_like(u_wind, STD_ATM_PA)

        ds = ds.assign(
            wind_u = u_wind,
            wind_v = v_wind,
            msl = msl_pa,
            wind_speed = wind_speed,
            wind_stress = wind_stress,
        )
        ds['wind_speed'].attrs = {'units': 'm s**-1', 'long_name': '10m wind speed magnitude'}
        ds['wind_stress'].attrs = {'units': 'N m**-2', 'long_name': 'Surface wind stress'}
        ds['msl'].attrs = {'units': 'Pa', 'long_name': 'Mean sea level pressure'}

        return ds

    def regrid_to_patch(self, ds: xr.Dataset, patch: DomainPatch) -> xr.Dataset:
        """Wraps [0, 360] or [-180, 180] source longitudes around patch.center_lon & interpolates onto 256x256 (y, x)."""

        ds = self.calculate_wind_stress(ds)
        lat_coord = next((c for c in ('latitude', 'lat', 'y') if c in ds.coords), None)
        lon_coord = next((c for c in ('longitude', 'lon', 'x') if c in ds.coords), None)
        if not lat_coord or not lon_coord:
            raise KeyError(f"Cannot identify lat/lon coordinates in {list(ds.coords.keys())}")

        lat_1d, lon_1d = patch.grid_1d()
        ds_wrapped = (
            ds[['wind_u', 'wind_v', 'msl', 'wind_speed', 'wind_stress']]
            .assign_coords({lon_coord: patch.wrap_lon(ds[lon_coord].values)})
            .sortby(lon_coord)
            .sortby(lat_coord)
        )

        sampled = ds_wrapped.interp({lon_coord: lon_1d, lat_coord: lat_1d}, method = 'linear')
        if lat_coord != 'y' or lon_coord != 'x':
            rename_map = {}
            if lat_coord != 'y':
                rename_map[lat_coord] = 'y'
            if lon_coord != 'x':
                rename_map[lon_coord] = 'x'
            sampled = sampled.rename(rename_map)

        sampled.attrs.update(patch.to_attrs())

        return sampled

    def export_forcing_data(self, ds: xr.Dataset, output_filename: str, patch: DomainPatch | None = None) -> Path:
        """Exports processed meteorological forcing fields to compressed NetCDF."""

        if patch is not None:
            ds_out = self.regrid_to_patch(ds, patch)
        else:
            ds_out = ds[['wind_u', 'wind_v', 'msl', 'wind_speed', 'wind_stress']]

        out_path = Path(output_filename)
        if not out_path.is_absolute() and out_path.parent == Path('.'):
            out_path = PROCESSED_DIR/out_path.name

        out_path.parent.mkdir(parents = True, exist_ok = True)
        logging.info(f"Writing forcing cube to NetCDF: {out_path}")
        ds_out.to_netcdf(out_path, engine = 'h5netcdf', encoding = {v: NC_COMP for v in ds_out.data_vars})
        logging.info("Export complete.")

        return out_path


def main():
    parser = argparse.ArgumentParser(description = "Ingests raw GRIB2/NetCDF meteorology & exports global DomainPatch forcing grids.")
    parser.add_argument('--input', required = True, help = "Path to raw GRIB2/NetCDF forecast file.")
    parser.add_argument('--output', required = True, help = "Output NetCDF (.nc) filename.")
    parser.add_argument('--lat', type = float, default = None, help = "Optional center latitude for 256x256 DomainPatch regridding.")
    parser.add_argument('--lon', type = float, default = None, help = "Optional center longitude for 256x256 DomainPatch regridding.")

    args = parser.parse_args()

    try:
        processor = GribProcessor(args.input)
        raw_ds = processor.load_dataset()
        forced_ds = processor.calculate_wind_stress(raw_ds)
        patch = DomainPatch.from_coords(args.lat, args.lon) if (args.lat is not None and args.lon is not None) else None
        processor.export_forcing_data(forced_ds, args.output, patch = patch)
    except Exception as e:
        logging.critical(f"Assimilation pipeline failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
