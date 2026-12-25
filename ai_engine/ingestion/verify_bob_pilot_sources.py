# verify_bob_pilot_sources.py
"""Probes NOAA STOFS-2D-Global S3, Open-Meteo ERA5, and NOAA ERDDAP availability for Bay of Bengal pilot cyclones."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import argparse
import json
import logging
import sys

import requests
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.global_catalog import StormEvent, get_catalog_events


logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")

S3_HTTP_BASE = "https://s3.us-east-1.amazonaws.com/noaa-gestofs-pds"
OPEN_METEO_ERA5_URL = "https://archive-api.open-meteo.com/v1/era5"
ERDDAP_ETOPO_INFO = "https://coastwatch.pfeg.noaa.gov/erddap/info/ETOPO_2022_v1_60s/index.json"


def select_bob_pilot_cyclones(min_count: int = 5) -> list[StormEvent]:
    """Selects curated Bay of Bengal cyclone events (excludes Arabian Sea and calm-tide baselines)."""
    ni_cyclones = get_catalog_events(basins=['NI'], include_baselines=False)
    # Bay of Bengal spans ~79E..98E (exclude Arabian Sea <78E such as Biparjoy & Tej)
    bob = [ev for ev in ni_cyclones if ev.patch.center_lon >= 78.0]
    bob.sort(key=lambda e: e.date_str, reverse=True)
    return bob[:max(min_count, len(bob))]


def _probe_http(url: str, timeout: int = 8) -> dict:
    try:
        r = requests.get(url, timeout=timeout)
        return {
            'url': url,
            'http_status': int(r.status_code),
            'reachable': bool(r.status_code == 200),
            'body_preview': r.text[:200],
            'error': None,
        }
    except Exception as exc:
        return {
            'url': url,
            'http_status': None,
            'reachable': False,
            'body_preview': '',
            'error': f"{type(exc).__name__}: {exc}",
        }


# NOAA's archived inventory also uses estofs.YYYYMMDD through January 2023.
PREFIXES = ('stofs_2d_glo.', 'estofs.', 'gestofs.')


def list_fields(prefix, timeout):
    """Read complete anonymous listings. An error or incomplete page is never an empty archive."""
    params = {'list-type': '2', 'prefix': prefix, 'max-keys': 1000}
    fields = []
    count = 0
    status = None
    try:
        while True:
            r = requests.get(S3_HTTP_BASE, params=params, timeout=timeout)
            status = r.status_code
            r.raise_for_status()
            root = ET.fromstring(r.content)
            if (root.findtext('{*}Prefix') != prefix or
                    root.findtext('{*}IsTruncated') not in ('true', 'false')):
                raise ValueError('Unexpected listing')
            entries = root.findall('{*}Contents')
            count += len(entries)
            for item in entries:
                key = item.findtext('{*}Key')
                if '.fields.' in key and key.endswith('.nc') and 'max' not in key:
                    fields.append({'key': key, 'bytes': int(item.findtext('{*}Size')),
                                   'etag': item.findtext('{*}ETag')})
            if root.findtext('{*}IsTruncated') == 'false':
                break
            token = root.findtext('{*}NextContinuationToken')
            if not token or token == params.get('continuation-token'):
                raise ValueError('Incomplete listing')
            params['continuation-token'] = token
        return dict(http_status=status, reachable=True, keys=count, fields=fields, error=None)
    except (requests.RequestException, ET.ParseError, ValueError, TypeError) as exc:
        return dict(http_status=status, reachable=False, keys=None, fields=[], error=str(exc))


def verify_bob_pilot_sources(output_json: Path | None = None, timeout: int = 8) -> dict:
    """Probes live external data sources for the Bay of Bengal cyclone pilot and reports verified/blocked status."""
    bob_events = select_bob_pilot_cyclones(min_count=5)

    # Probe representative endpoints once plus per-storm S3 prefixes
    era5_probe = _probe_http(
        f"{OPEN_METEO_ERA5_URL}?latitude=20.0&longitude=86.0&start_date=2024-10-24&end_date=2024-10-24&hourly=wind_speed_10m,wind_direction_10m,pressure_msl",
        timeout=timeout,
    )
    erddap_probe = _probe_http(ERDDAP_ETOPO_INFO, timeout=timeout)

    storm_results = []
    verified_s3_count = 0
    for ev in bob_events:
        prefix_probes = {p: list_fields(f'{p}{ev.date_str}/', timeout) for p in PREFIXES}
        keys = [o['key'] for probe in prefix_probes.values() for o in probe['fields']]
        found_prefix = next((p for p in PREFIXES if any(
            key.startswith(p) and key.endswith('.fields.cwl.nc') for key in keys)), None)
        has_cwl, has_vel, has_htp, has_swl = (
            any(key.endswith(f'.fields.{kind}.nc') for key in keys)
            for kind in ('cwl', 'cwl.vel', 'htp', 'swl')
        )
        logging.info('%s: %d relevant field files', ev.storm_name, len(keys))

        if found_prefix:
            verified_s3_count += 1

        storm_results.append({
            'event_id': ev.event_id,
            'storm_name': ev.storm_name,
            'date_str': ev.date_str,
            'patch_id': ev.patch.patch_id,
            'center_lat': ev.patch.center_lat,
            'center_lon': ev.patch.center_lon,
            'category_note': ev.category_note,
            's3_verified': bool(found_prefix),
            's3_prefix_found': found_prefix,
            'has_cwl': has_cwl,
            'has_cwl_vel': has_vel,
            'has_htp': has_htp,
            'has_swl': has_swl,
            's3_probes': prefix_probes,
            'status': ('listed_only' if found_prefix else
                       'unknown_access_or_listing_error' if any(not pr['reachable'] for pr in prefix_probes.values())
                       else 'no_cwl_in_checked_prefixes'),
        })

    sandbox_blocked = (not era5_probe['reachable'] and not erddap_probe['reachable']
                       and all(not p['reachable'] for sr in storm_results for p in sr['s3_probes'].values()))

    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'pilot_basin': 'NI_Bay_of_Bengal',
        'num_candidate_cyclones': len(bob_events),
        'num_s3_verified': verified_s3_count,
        'sandbox_network_egress_blocked': bool(sandbox_blocked),
        'endpoints': {
            'open_meteo_era5': {'http_status': era5_probe['http_status'], 'reachable': era5_probe['reachable'], 'error': era5_probe['error']},
            'noaa_erddap_etopo2022': {'http_status': erddap_probe['http_status'], 'reachable': erddap_probe['reachable'], 'error': erddap_probe['error']},
        },
        'candidate_cyclones': storm_results,
        'scope': 'Public listing only. Verification here means CWL key listed, not data acquisition or content validation.',
    }

    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2))
        logging.info(f"Wrote Bay of Bengal pilot feasibility report to {output_json}")

    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Verify NOAA STOFS-2D-Global & ERA5 availability for Bay of Bengal pilot cyclones.")
    parser.add_argument('--output', type=str, default=None, help="Optional JSON report path.")
    args = parser.parse_args()
    rep = verify_bob_pilot_sources(output_json=Path(args.output) if args.output else None)
    print(json.dumps(rep, indent=2))
