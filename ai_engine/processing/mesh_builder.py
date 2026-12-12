# mesh_builder.py


from pathlib import Path
from rioxarray.merge import merge_arrays

import argparse, logging, rioxarray, sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import PROCESSED_DIR


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


class MeshBuilder:

    """Fuses bathymetric (ocean) & topographic (land) GeoTIFF datasets into a continuous hydrodynamic computational mesh anywhere on Earth."""

    def __init__(self, land_dem_path, bathymetry_path):
        self.srtm_path = Path(land_dem_path)
        self.bathymetry_path = Path(bathymetry_path)

        if not self.srtm_path.exists() or not self.bathymetry_path.exists():
            raise FileNotFoundError(f"Either land DEM or bathymetry data not found at {self.srtm_path} or {self.bathymetry_path}")

    def build_unified_mesh(self):
        """Loads, aligns CRS, resamples, & merges terrestrial DEM & ocean bathymetry into a unified xarray DataArray."""

        logging.info(f"Loading land DEM ({self.srtm_path.name}) & ocean bathymetry ({self.bathymetry_path.name})...")

        land = rioxarray.open_rasterio(self.srtm_path, masked = True)
        ocean = rioxarray.open_rasterio(self.bathymetry_path, masked = True)

        if land.rio.crs != ocean.rio.crs:
            logging.info("CRS mismatch detected. Reprojecting bathymetry to match land DEM CRS...")
            ocean = ocean.rio.reproject(land.rio.crs)

        logging.info("Resampling bathymetry onto land DEM pixel grid...")
        ocean_resampled = ocean.rio.reproject_match(land, resampling = 5)

        logging.info("Merging land DEM & ocean bathymetry into unified mesh...")
        # Land priority first: valid terrestrial elevations (>0m) take precedence; masked/NaN ocean pixels fall through to resampled bathymetry.
        unified_mesh = merge_arrays([land, ocean_resampled])

        return unified_mesh

    def export_mesh(self, mesh, output_filename):
        out_path = Path(output_filename)
        if not out_path.is_absolute() and out_path.parent == Path('.'):
            out_path = PROCESSED_DIR/out_path.name

        out_path.parent.mkdir(parents = True, exist_ok = True)

        logging.info(f"Writing continuous computational mesh to {out_path}...")
        mesh.rio.to_raster(out_path, tiled = True, compress = 'lzw')
        logging.info("Mesh generation complete.")

        return out_path


def main():
    parser = argparse.ArgumentParser(description = "Builds a unified computational mesh from land DEM & ocean bathymetry GeoTIFFs.")
    parser.add_argument('--land', required = True, help = "Path to terrestrial DEM GeoTIFF (Copernicus GLO-30 / SRTM).")
    parser.add_argument('--ocean', required = True, help = "Path to ocean bathymetry GeoTIFF (ETOPO1 / GEBCO).")
    parser.add_argument('--output', required = True, help = "Output GeoTIFF mesh filename.")

    args = parser.parse_args()

    try:
        builder = MeshBuilder(args.land, args.ocean)
        mesh = builder.build_unified_mesh()
        builder.export_mesh(mesh, args.output)
    except Exception as e:
        logging.critical(f"Mesh build failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
