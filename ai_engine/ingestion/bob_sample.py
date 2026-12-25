"""Sample or extend regional ADCIRC/GFS fields. No training or global file downloads."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import hashlib
import json
import sys

import eccodes as ec
import numpy as np
import requests
import s3fs
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ingestion.global_catalog import get_catalog_events, split_by_canonical_storm_id

FIELDS = {'cwl.nc': ('zeta',), 'cwl.vel.nc': ('u-vel', 'v-vel')}
GFS = {'PRMSL:mean sea level': 'msl', 'UGRD:10 m above ground': 'wind_u', 'VGRD:10 m above ground': 'wind_v'}


@contextmanager
def open_field(fs, key):
    with fs.open('noaa-gestofs-pds/' + key, 'rb', block_size=262144, cache_type='readahead') as f:
        with xr.open_dataset(f, engine='h5netcdf', drop_variables=['nvel','nope','nbou','element'],
                             create_default_indexes=False) as ds:
            yield ds


def locate(ds, patch, preferred):
    # Prefer one nearby chunk with at least 128 nodes. Check the mesh for every event.
    size = ds.zeta.encoding['chunksizes'][1]
    best = None
    for start in sorted(range(0, ds.x.size, size), key=lambda i: abs(i-preferred)):
        sl = slice(start, start+size)
        lat = ds.y[sl].values
        if not np.any(abs(lat-patch.center_lat) <= 2):
            continue
        lon = ds.x[sl].values
        keep = np.where((abs(lat-patch.center_lat) <= 2) & (abs(lon-patch.center_lon) <= 2))[0]
        if len(keep) < 8:
            continue
        dist = np.hypot(lat[keep]-patch.center_lat, lon[keep]-patch.center_lon)
        idx = np.sort(keep[dist.argsort()[:128]])
        if best is None or dist.min() < best[0]:
            best = (dist.min(), start, sl, idx, lat[idx], lon[idx])
        if len(idx) == 128 and dist.min() < 1:
            break
    if best is None:
        raise ValueError('No regional nodes')
    return best[1:]


def weather_ranges(session, url, date):
    r = session.get(url+'.idx', timeout=20)
    r.raise_for_status()
    lines = r.text.splitlines()
    ranges = {}
    for field in GFS:
        i, = [i for i, line in enumerate(lines) if f':d={date}00:{field}:' in line]
        ranges[field] = (int(lines[i].split(':')[1]), int(lines[i+1].split(':')[1])-1)
    return ranges


def weather(session, url, date, lead, lat, lon, ranges=None):
    ranges = ranges or weather_ranges(session, url, date)
    data, checks = {}, {}
    for field, (lo, hi) in ranges.items():
        if hi-lo > 4000000:
            raise ValueError('Unexpected GRIB size')
        with session.get(url, headers={'Range': f'bytes={lo}-{hi}'}, stream=True, timeout=30) as r:
            if r.status_code != 206 or not r.headers.get('Content-Range','').startswith(f'bytes {lo}-{hi}/'):
                raise ValueError('Range access unavailable')
            buf = r.content
        gid = ec.codes_new_from_message(buf)
        try:
            if (ec.codes_get(gid,'dataDate') != int(date) or ec.codes_get(gid,'dataTime') != 0
                    or ec.codes_get(gid,'endStep') != lead or ec.codes_get(gid,'stepUnits') != 1):
                raise ValueError('GFS cycle/time mismatch')
            name = GFS[field]
            units = ec.codes_get(gid, 'units')
            if units != ('Pa' if name == 'msl' else 'm s**-1'):
                raise ValueError(f'Unexpected units {units}')
            y, x = np.rint((90-lat)*4).astype(int), np.rint(lon*4).astype(int)
            if (ec.codes_get(gid,'Ni'), ec.codes_get(gid,'Nj'), ec.codes_get(gid,'scanningMode')) != (1440,721,0):
                raise ValueError('Unexpected GFS grid')
            data[name] = ec.codes_get_values(gid).reshape(721,1440)[y,x]
            checks[name] = dict(bytes=[lo,hi], units=units, sha256=hashlib.sha256(buf).hexdigest())
        finally:
            ec.codes_release(gid)
    return data, checks


def sample(fs, session, event, header, out, preferred):
    keys = {}
    for suffix, names in FIELDS.items():
        key, = [k for k in header['fields'] if k.endswith('.fields.'+suffix)]
        meta = header['fields'][key]
        if not meta['hourly'] or meta['count'] != 186 or any(n not in meta['variables'] for n in names):
            raise ValueError('Missing field or time coverage')
        keys[suffix] = key
    if any(len(v.get('records', [])) != 3 for v in header['gfs_endpoint_checks'].values()):
        raise ValueError('No complete GFS endpoint checks')
    date = event.date_str
    cycle = np.datetime64(f'{date[:4]}-{date[4:6]}-{date[6:]}T00')
    times = cycle + np.arange(2).astype('timedelta64[h]')
    vals = {}
    for suffix, key in keys.items():
        with open_field(fs, key) as ds:
            if not np.array_equal(ds.time.values[5:7], times):
                raise ValueError('CWL cycle mismatch')
            if suffix == 'cwl.nc':
                start, sl, idx, lat, lon = locate(ds, event.patch, preferred)
            else:
                np.testing.assert_array_equal(ds.x[sl].values[idx], lon)
                np.testing.assert_array_equal(ds.y[sl].values[idx], lat)
            for name in FIELDS[suffix]:
                if ds[name].attrs.get('units') != ('m' if name == 'zeta' else 'm s-1'):
                    raise ValueError('Unexpected ADCIRC units')
                vals[name] = ds[name][5:7, sl].values[:,idx]
    good = np.logical_and.reduce([np.all(np.isfinite(a) & (abs(a)<25),axis=0) for a in vals.values()])
    if not good.any() or not any(np.any(vals[k][:,good]) for k in ('u-vel','v-vel')):
        raise ValueError('Empty or invalid current sample')
    gfs = []
    for lead in range(2):
        url = header['gfs_index_prefix'] + f'f{lead:03d}'
        fields, checks = weather(session, url, date, lead, lat, lon)
        gfs.append(dict(url=url, fields=checks))
        for k, v in fields.items():
            vals.setdefault(k, []).append(v)
    arrays = {k: (('time','node'), np.asarray(v)[:,good]) for k,v in vals.items()}
    ds = xr.Dataset(arrays, coords={'time':times, 'node':idx[good]+start,
                    'x': ('node',lon[good]), 'y': ('node',lat[good])}, attrs=event.to_metadata())
    for k in vals:
        if not np.isfinite(ds[k]).all():
            raise ValueError('Nonfinite data')
        ds[k].attrs['units'] = 'Pa' if k == 'msl' else 'm' if k == 'zeta' else 'm s-1'
    if not bool(((ds.msl>50000) & (ds.msl<120000)).all()):
        raise ValueError('Pressure range')
    ds.attrs.update(scope='source verification only', cycle_utc=str(cycle)+'Z',
                    weather_source='GFS 0.25 degree nearest grid cell, same cycle, forcing equivalence unknown')
    path = out / f'{event.event_id}.nc'
    ds.to_netcdf(path, engine='h5netcdf')
    return start, dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       keys=keys, gfs=gfs, nodes=int(good.sum()), times=list(map(str,times)))


def extend(fs, session, header, old, item, out, through):
    """Append only missing forecast hours for a locked node set. Fail on gaps."""
    date = str(old.attrs['date_str'])
    cycle = np.datetime64(old.attrs['cycle_utc'].removesuffix('Z'))
    times = cycle + np.arange(through+1).astype('timedelta64[h]')
    start = len(old.time)
    if start >= len(times) or not np.array_equal(times[:start],old.time.values):
        raise ValueError('Expected shorter hourly sample from this cycle')
    if header['cycle'] != date+'T00Z' or header['event_id'] != old.attrs['event_id']:
        raise ValueError('Different event or cycle')
    base = f'https://s3.us-east-1.amazonaws.com/noaa-gfs-bdp-pds/gfs.{date}/00/atmos/gfs.t00z.pgrb2.0p25.'
    urls = [base+f'f{i:03d}' for i in range(start, through+1)]
    # Confirm every required GFS record before transferring any regional fields.
    indexes = [weather_ranges(session,url,date) for url in urls]
    ids = old.node.values
    span = slice(int(ids.min()), int(ids.max())+1)
    local = ids-ids.min()
    values = {}
    for suffix, names in FIELDS.items():
        key = item['keys'][suffix]
        meta = header['fields'][key]
        if not meta['hourly'] or meta['count'] < through+6 or not set(names) <= set(meta['variables']):
            raise ValueError('Incomplete ADCIRC coverage')
        with open_field(fs,key) as ds:
            np.testing.assert_array_equal(ds.time.values[5:through+6],times)
            for coord in ('x','y'):
                np.testing.assert_array_equal(ds[coord][span].values[local],old[coord].values)
            for name in names:
                if ds[name].attrs.get('units') != old[name].attrs['units']:
                    raise ValueError(f'Unexpected units for {name}')
                arr = ds[name][start+5:through+6,span].values[:,local]
                if not np.isfinite(arr).all() or (abs(arr)>25).any():
                    raise ValueError(f'Missing or invalid {name}')
                values[name] = arr
    checks = list(item['gfs'])
    for lead,(url,ranges) in enumerate(zip(urls,indexes), start):
        data, details = weather(session,url,date,lead,old.y.values,old.x.values,ranges)
        checks.append(dict(url=url,fields=details))
        for k, v in data.items():
            if not np.isfinite(v).all():
                raise ValueError(f'Missing {k}')
            values.setdefault(k,[]).append(v)
    more = xr.Dataset({k:(('time','node'),np.asarray(v),old[k].attrs) for k,v in values.items()},
                      coords={'time':times[start:], 'x':old.x, 'y':old.y, 'node':old.node})
    combined = xr.concat([old,more],dim='time')
    target = out/item['file']
    combined.to_netcdf(target,engine='h5netcdf',mode='w')
    return dict(item, gfs=checks, times=list(map(str,times)), sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def extend_pilot(fs,session,args,headers):
    previous = json.loads((args.reuse/'manifest.json').read_text())
    records = {r['event_id']:r for r in headers}
    sources = [args.reuse/s['file'] for s in previous['samples']]
    split = split_by_canonical_storm_id(sources)[-1]
    if split != previous['split']:
        raise ValueError('Source split changed')
    output = args.out/'manifest.json'
    result = json.loads(output.read_text()) if output.exists() else dict(
        scope='extended regional samples only', training_windows=0, split=split,
        through_hour=args.through_hour, samples=[], errors={})
    if result['split'] != split or result['through_hour'] != args.through_hour:
        raise ValueError('Incompatible resume directory')
    for source,item in zip(sources,previous['samples']):
        if hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Input checksum mismatch')
        done = next((e for e in result['samples'] if e['file']==source.name),None)
        if done:
            if hashlib.sha256((args.out/source.name).read_bytes()).hexdigest() != done['sha256']:
                raise ValueError('Resume checksum mismatch')
            continue
        try:
            with xr.open_dataset(source,engine='h5netcdf') as sample_ds:
                new = extend(fs,session,records[source.stem],sample_ds,item,args.out,args.through_hour)
            result['samples'].append(new)
            result['errors'].pop(source.name,None)
        except Exception as error:
            result['errors'][source.name] = str(error)[:400]
        output.write_text(json.dumps(result,indent=2))
    if result['errors']:
        raise SystemExit('Incomplete extension. Inspect manifest and resume with the same command.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('headers', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--reuse', type=Path, help='Previously verified regional sample directory')
    p.add_argument('--through-hour', type=int, default=1, help='Last inclusive lead to fetch')
    args = p.parse_args()
    if not 1 <= args.through_hour <= 120 or (args.through_hour > 1) != bool(args.reuse):
        p.error('Extension requires both --reuse and --through-hour 2..120')
    if args.reuse and args.reuse.resolve() == args.out.resolve():
        p.error('Use a separate output directory')
    headers = [json.loads(line) for line in args.headers.read_text().splitlines()]
    resume = args.reuse and (args.out/'manifest.json').is_file()
    args.out.mkdir(parents=True, exist_ok=bool(resume))
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={'region_name':'us-east-1',
                          'endpoint_url':'https://s3.us-east-1.amazonaws.com'},
                          config_kwargs={'retries':{'max_attempts':2}, 'read_timeout':30})
    events = {ev.event_id: ev for ev in get_catalog_events()}
    result = dict(scope='source samples only', training_windows=0, samples=[], errors={})
    preferred = 0
    with requests.Session() as session:
        if args.reuse:
            return extend_pilot(fs,session,args,headers)
        for header in headers:
            if len(result['samples']) == 5:
                break
            eid = header['event_id']
            if eid not in events or not eid.startswith('NI_'):
                continue
            try:
                preferred, entry = sample(fs, session, events[eid], header, args.out, preferred)
                result['samples'].append(entry)
                print(eid, entry['nodes'], flush=True)
            except Exception as exc:
                result['errors'][eid] = str(exc)[:500]
                print(eid, type(exc).__name__, str(exc)[:220], flush=True)
            paths = [args.out/x['file'] for x in result['samples']]
            result['split'] = split_by_canonical_storm_id(paths)[-1]
            (args.out/'manifest.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
