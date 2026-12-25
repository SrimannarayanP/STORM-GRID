"""Read only NetCDF headers/time axes and GFS indexes for one listed cycle per storm."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import requests
import s3fs
import xarray as xr


def inspect_header(obj):
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={'region_name': 'us-east-1',
                          'endpoint_url': 'https://s3.us-east-1.amazonaws.com'},
                          config_kwargs={'connect_timeout': 8, 'read_timeout': 12,
                                         'retries': {'max_attempts': 1}})
    with fs.open('noaa-gestofs-pds/' + obj['key'], 'rb', block_size=131072, cache_type='blockcache',
                 size=obj['bytes']) as src, xr.open_dataset(
                     src, engine='h5netcdf', drop_variables=['nvel','nope','nbou','element'], create_default_indexes=False) as ds:
        t = ds.time.values
        return {'variables': {k: {'shape': list(v.shape), 'units': v.attrs.get('units'),
                                   'chunks': v.encoding.get('chunksizes')} for k, v in ds.variables.items()
                              if k in ('x', 'y', 'time', 'zeta', 'u-vel', 'v-vel', 'pressure', 'windx', 'windy')},
                'names': sorted(ds.variables), 'time_units': ds.time.encoding.get('units'),
                'first': str(t[0]), 'last': str(t[-1]), 'count': len(t),
                'hourly': bool(np.all(np.diff(t) == np.timedelta64(1, 'h')))}


def check_event(event):
    date = event['date_str']
    fields = {}
    for probe in event['s3_probes'].values():
        for obj in probe['fields']:
            key = obj['key']
            if '.t00z.fields.' not in key:
                continue
            try:
                fields[key] = inspect_header(obj)
            except Exception as e:
                fields[key] = {'access_error': str(e)[:350]}
            print(key, fields[key].get('access_error', 'read'), flush=True)
    base = f'https://s3.us-east-1.amazonaws.com/noaa-gfs-bdp-pds/gfs.{date}/00/atmos/gfs.t00z.pgrb2.0p25.'
    gfs = {}
    for hour in ('f000', 'f180'):
        try:
            r = requests.get(base + hour + '.idx', timeout=10)
            gfs[hour] = {'http': r.status_code, 'records': [v for v in r.text.splitlines() if
                         any(n in v for n in (':UGRD:10 m above ground:', ':VGRD:10 m above ground:',
                                             ':PRMSL:mean sea level:'))] if r.ok else []}
        except requests.RequestException as e:
            gfs[hour] = {'access_error': str(e)[:350]}
    return {'event_id': event['event_id'], 'cycle': date + 'T00Z', 'fields': fields,
            'gfs_index_prefix': base, 'gfs_endpoint_checks': gfs, 'acquired': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    events = json.loads(args.inventory.read_text())['candidate_cyclones']
    with ProcessPoolExecutor(3) as workers, args.output.open('x') as out:
        for result in workers.map(check_event, events):
            print(json.dumps(result, default=str), file=out, flush=True)
