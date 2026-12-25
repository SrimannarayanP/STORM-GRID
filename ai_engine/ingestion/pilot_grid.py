"""Verify source samples, attach native ADCIRC depth and make interior test grids."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import s3fs
import xarray as xr
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DomainPatch
from ingestion.bob_sample import open_field
from ingestion.global_catalog import split_by_canonical_storm_id


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_depth(fs, key, sample, out):
    """Read only the required static depth range after inspecting variable metadata."""
    with open_field(fs, key) as src:
        depth = src.depth
        if depth.dims != src.x.dims or depth.attrs.get('units') != 'm':
            raise ValueError('Unverified depth variable')
        print(key, depth.attrs, flush=True)
        ids = sample.node.values
        span = slice(int(ids.min()), int(ids.max())+1)
        local = ids-ids.min()
        for name in ('x', 'y'):
            np.testing.assert_array_equal(src[name][span].values[local], sample[name].values)
        values = depth[span].values[local]
        if not np.isfinite(values).all() or np.any(abs(values) > 12000):
            raise ValueError('Invalid ADCIRC depth')
        data = dict(key=key, attrs=dict(depth.attrs), nodes=ids.tolist(), values=values.tolist())
        out.write_text(json.dumps(data, default=str))


def grid(sample, depth, key, vel_key):
    # Use a square strictly inside the convex hull. No fabricated land or edge fill.
    if depth['key'] != key or depth['nodes'] != sample.node.values.tolist():
        raise ValueError('Mismatched depth slice')
    attrs = depth['attrs']
    if attrs['units'] != 'm' or not ('depth' in str(attrs).lower() or attrs.get('positive') == 'down'):
        raise ValueError('Unverified bathymetry convention')
    pts = np.column_stack((sample.x.values, sample.y.values))
    center = np.round(pts.mean(0), 5)
    planes = ConvexHull(pts).equations
    r = np.min(-(planes[:,:2] @ center + planes[:,2])/np.abs(planes[:,:2]).sum(1))
    if r < .02:
        raise ValueError('Insufficient interior support')
    patch = DomainPatch(sample.attrs['patch_id']+'_interior', center[1], center[0], span_deg=1.8*r, resolution=16)
    gx, gy = patch.meshgrid()
    def interp(values):
        arr = LinearNDInterpolator(pts, values)(gx,gy).astype('float32')
        if not np.isfinite(arr).all():
            raise ValueError('Extrapolation or missing field')
        return arr
    topo = -interp(np.asarray(depth['values']))
    if not (topo < 0).any():
        raise ValueError('No ocean cells')
    meta = dict(sample.attrs)
    meta.update(patch.to_attrs())
    meta.update(scope='small interior grid for pipeline verification', topo_is_synthetic=0,
                topo_source='ADCIRC depth, positive down', elevation_datum='Model_MSL_combined_water_level',
                weather_source='GFS', weather_sampling='0.25 degree nearest at nodes then linear on grid',
                weather_cycle_utc=sample.attrs['cycle_utc'], adcirc_cycle_utc=sample.attrs['cycle_utc'],
                s3_cwl_uri='s3://noaa-gestofs-pds/'+key, s3_vel_uri='s3://noaa-gestofs-pds/'+vel_key,
                velocity_is_synthetic_fallback=0, has_true_adcirc_vel=1, wind_is_zero_fallback=0,
                msl_is_fallback_constant=0, forcing_units_declared=1)
    arrays = {'topo':(('y','x'),topo,{'units':'m'})}
    for src,dst in [('zeta','surge_h'),('u-vel','surge_u'),('v-vel','surge_v'),
                    ('wind_u','wind_u'),('wind_v','wind_v'),('msl','msl')]:
        units = sample[src].attrs.get('units')
        if units != ('m' if src == 'zeta' else 'Pa' if src == 'msl' else 'm s-1'):
            raise ValueError(f'Invalid units for {src}')
        value = interp(sample[src].values.T).transpose(2,0,1)
        if dst.startswith('surge_'):
            value[:,topo>=0] = 0.
        arrays[dst] = (('time','y','x'),value,{'units':units})
    cube = xr.Dataset(arrays, coords={'time':sample.time,'y':gy[:,0],'x':gx[0]}, attrs=meta)
    cube.x.attrs['units'] = 'degrees_east'
    cube.y.attrs['units'] = 'degrees_north'
    return cube


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('samples', type=Path)
    p.add_argument('depths', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--fetch-depth', action='store_true', help='Only for missing depth slices')
    args = p.parse_args()
    manifest = json.loads((args.samples/'manifest.json').read_text())
    args.depths.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={'region_name':'us-east-1',
                          'endpoint_url':'https://s3.us-east-1.amazonaws.com'}) if args.fetch_depth else None
    files = [args.samples/item['file'] for item in manifest['samples']]
    split = split_by_canonical_storm_id(files)[-1]
    if split != manifest['split']:
        raise ValueError('Source split mismatch')
    result = dict(split=split, grids=[], failures={})
    for path,item in zip(files,manifest['samples']):
        try:
            if digest(path) != item['sha256']:
                raise ValueError('Source hash mismatch')
            with xr.open_dataset(path,engine='h5netcdf') as sample:
                times = sample.time.values
                np.testing.assert_array_equal(times, np.array(item['times'],dtype='datetime64[h]'))
                if not np.all(np.diff(times) == np.timedelta64(1,'h')):
                    raise ValueError('Incomplete time coverage')
                key = item['keys']['cwl.nc']
                depth_path = args.depths / (path.stem+'.json')
                if not depth_path.exists() and args.fetch_depth:
                    fetch_depth(fs,key,sample,depth_path)
                cube = grid(sample,json.loads(depth_path.read_text()),key,item['keys']['cwl.vel.nc'])
                target = args.out / ('structured_surge_'+path.name)
                if not target.exists():
                    cube.to_netcdf(target,engine='h5netcdf')
                with xr.open_dataset(target,engine='h5netcdf') as check:
                    xr.testing.assert_identical(check, cube)
                result['grids'].append(dict(event_id=path.stem, sha256=digest(target), depth_sha256=digest(depth_path),
                                            source_sha256=item['sha256'], grid=target.name, n_times=len(times),
                                            wet_cells=int((cube.topo<0).sum()), span_deg=cube.attrs['span_deg']))
                print(path.stem, 'verified', flush=True)
        except Exception as e:
            result['failures'][path.stem] = str(e)[:500]
            print(path.stem,type(e).__name__,str(e)[:200],flush=True)
        (args.out/'grid_manifest.json').write_text(json.dumps(result,indent=2))
    if result['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
