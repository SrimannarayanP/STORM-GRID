# global_catalog.py


from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import io, json, logging, re, requests, sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from config import DEFAULT_SPAN_DEG, GRID_RES, IBTRACS_CACHE_PATH, DomainPatch, canonical_lon, slugify_coords


logging.basicConfig(level = logging.INFO, format = "%(asctime)s - [%(levelname)s] - %(message)s")


WMO_BASINS = {
    'NA': 'North Atlantic',
    'EP': 'Eastern North Pacific',
    'WP': 'Western North Pacific',
    'NI': 'North Indian Ocean (Bay of Bengal & Arabian Sea)',
    'SI': 'South-West & South-East Indian Ocean',
    'SP': 'South Pacific & Australian Region',
}

IBTRACS_LAST3Y_URL = 'https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.last3years.list.v04r01.csv'


@dataclass(frozen = True)
class StormEvent:

    """Catalog entry pairing a specific tropical/extratropical cyclone cycle date with its target coastal DomainPatch."""

    event_id: str
    storm_name: str
    basin: str
    date_str: str
    patch: DomainPatch
    category_note: str = ''
    is_baseline: bool = False

    @property
    def hemisphere(self) -> str:

        return self.patch.hemisphere

    @property
    def event_type(self) -> str:

        return 'calm_tide_baseline' if self.is_baseline else 'cyclone'

    def to_metadata(self) -> dict:
        meta = self.patch.to_attrs()
        meta.update({
            'event_id': self.event_id,
            'storm_name': self.storm_name,
            'basin': self.basin,
            'date_str': self.date_str,
            'category_note': self.category_note,
            'is_baseline': int(self.is_baseline),
            'event_type': self.event_type,
        })

        return meta


def _evt(event_id: str, name: str, basin: str, date_str: str, patch_id: str, lat: float, lon: float, note: str = '', baseline: bool = False) -> StormEvent:
    patch = DomainPatch(patch_id = patch_id, center_lat = lat, center_lon = lon, span_deg = DEFAULT_SPAN_DEG, resolution = GRID_RES)

    return StormEvent(event_id = event_id, storm_name = name, basin = basin, date_str = date_str, patch = patch, category_note = note, is_baseline = baseline)


# Curated 52-event global multi-basin catalog (2021-2024, aligned with NOAA STOFS-2D-Global / GESTOFS S3 availability)
# Spans all 6 WMO cyclone basins, both hemispheres (NH f > 0 & SH f < 0), high-lat (>60N) coasts, +/-180 antimeridian crossings, & diverse tidal regimes.
GLOBAL_SEED_CATALOG: tuple[StormEvent, ...] = (
    # --- 1. North Atlantic (NA) ---
    _evt('NA_milton_20241009_tampa', 'Milton', 'NA', '20241009', 'tampa_fl_usa', 27.6, -82.7, 'Cat-3/5 Gulf of Mexico shelf surge'),
    _evt('NA_helene_20240926_bigbend', 'Helene', 'NA', '20240926', 'apalachee_fl_usa', 29.8, -83.8, 'Cat-4 Big Bend concave bay extreme surge'),
    _evt('NA_beryl_20240708_matagorda', 'Beryl', 'NA', '20240708', 'matagorda_tx_usa', 28.7, -95.8, 'Cat-1 Texas diurnal shelf surge'),
    _evt('NA_idalia_20230830_bigbend', 'Idalia', 'NA', '20230830', 'apalachee_fl_usa', 29.8, -83.8, 'Cat-3 Florida Big Bend surge'),
    _evt('NA_lee_20230916_novascotia', 'Lee', 'NA', '20230916', 'fundy_ns_can', 44.6, -65.5, 'Extratropical transition in macro-tidal Bay of Fundy'),
    _evt('NA_ian_20220928_fortmyers', 'Ian', 'NA', '20220928', 'fortmyers_fl_usa', 26.5, -82.1, 'Cat-4 SW Florida barrier-island surge'),
    _evt('NA_fiona_20220924_capebreton', 'Fiona', 'NA', '20220924', 'capebreton_ns_can', 46.2, -60.5, 'Deep-low extratropical cyclone high-lat surge'),
    _evt('NA_ida_20210829_louisiana', 'Ida', 'NA', '20210829', 'terrebonne_la_usa', 29.2, -90.5, 'Cat-4 Mississippi delta shallow marsh surge'),
    _evt('NA_tide_20240310_caribbean', 'CalmTide_NA', 'NA', '20240310', 'sanjuan_pr_usa', 18.4, -66.1, 'Micro-tidal deep Puerto Rico trench baseline', True),

    # --- 2. Eastern North Pacific (EP) ---
    _evt('EP_otis_20231025_acapulco', 'Otis', 'EP', '20231025', 'acapulco_gro_mex', 16.8, -99.9, 'Cat-5 steep narrow continental shelf + pressure dome'),
    _evt('EP_norma_20231021_cabos', 'Norma', 'EP', '20231021', 'lapaz_bcs_mex', 23.6, -110.1, 'Cat-2 Baja California peninsula surge'),
    _evt('EP_lidia_20231010_jalisco', 'Lidia', 'EP', '20231010', 'vallarta_jal_mex', 20.5, -105.4, 'Cat-4 Bahía de Banderas coastal surge'),
    _evt('EP_hilary_20230820_baja', 'Hilary', 'EP', '20230820', 'ensenada_bc_mex', 30.5, -116.0, 'Eastern Pacific coast northward-tracking surge'),
    _evt('EP_kay_20220908_vizcaino', 'Kay', 'EP', '20220908', 'vizcaino_bcs_mex', 27.5, -114.5, 'Central Baja Pacific shelf surge'),
    _evt('EP_agatha_20220530_oaxaca', 'Agatha', 'EP', '20220530', 'puertoangel_oax_mex', 15.7, -96.5, 'Cat-2 Gulf of Tehuantepec surge'),

    # --- 3. Western North Pacific (WP) ---
    _evt('WP_yagi_20240906_hainan', 'Yagi', 'WP', '20240906', 'haikou_qiongzhou_chn', 20.1, 110.3, 'Cat-5 Super Typhoon Qiongzhou Strait / Tonkin surge'),
    _evt('WP_shanshan_20240829_kyushu', 'Shanshan', 'WP', '20240829', 'kagoshima_jpn', 31.5, 130.6, 'Intense Kyushu bay & Ariake Sea surge'),
    _evt('WP_gaemi_20240724_taiwan', 'Gaemi', 'WP', '20240724', 'hualien_taiwan_ strait', 24.4, 121.2, 'Taiwan Strait + steep eastern trench typhoon'),
    _evt('WP_khanun_20230802_okinawa', 'Khanun', 'WP', '20230802', 'okinawa_jpn', 26.4, 127.8, 'Island chain reef + deep trench surge'),
    _evt('WP_doksuri_20230728_fujian', 'Doksuri', 'WP', '20230728', 'quanzhou_fujian_chn', 24.8, 118.8, 'Taiwan Strait funneling surge'),
    _evt('WP_mawar_20230524_guam', 'Mawar', 'WP', '20230524', 'guam_mariana_usa', 13.5, 144.8, 'Mariana Trench (-8000m) open-ocean pressure surge'),
    _evt('WP_merbok_20220917_alaska', 'Merbok_Ex', 'WP', '20220917', 'norton_sound_ak_usa', 63.8, -162.5, 'High-latitude (>60N, Copernicus DEM) Bering Sea surge'),
    _evt('WP_nanmadol_20220918_kyushu', 'Nanmadol', 'WP', '20220918', 'miyazaki_kyushu_jpn', 32.0, 131.2, 'Super Typhoon 910 hPa pressure dome + bay surge'),
    _evt('WP_rai_20211216_visayas', 'Rai', 'WP', '20211216', 'surigao_cebu_phl', 10.1, 125.2, 'Cat-5 Philippine archipelago channel surge'),

    # --- 4. North Indian Ocean (NI - Bay of Bengal & Arabian Sea) ---
    _evt('NI_fengal_20241130_puducherry', 'Fengal', 'NI', '20241130', 'puducherry_tn_ind', 12.0, 80.0, 'Cyclonic Storm Coromandel / Puducherry shelf surge'),
    _evt('NI_dana_20241024_odisha', 'Dana', 'NI', '20241024', 'odisha_ind', 20.0, 86.0, 'Odisha / Dhamra landfall peak surge'),
    _evt('NI_remal_20240526_sundarbans', 'Remal', 'NI', '20240526', 'sundarbans_bgd', 21.8, 89.2, 'Northern Bay of Bengal funnel macro-tidal surge'),
    _evt('NI_michaung_20231204_andhra', 'Michaung', 'NI', '20231204', 'nellore_ap_ind', 15.2, 80.3, 'Western Bay of Bengal east-facing coast surge'),
    _evt('NI_midhili_20231117_barisal', 'Midhili', 'NI', '20231117', 'barisal_meghna_bgd', 21.9, 90.2, 'Cyclonic Storm Meghna estuary macro-tidal surge'),
    _evt('NI_hamoon_20231024_chittagong', 'Hamoon', 'NI', '20231024', 'chittagong_coxs_bgd', 21.8, 91.9, 'Very Severe Cyclonic Storm eastern BoB surge'),
    _evt('NI_tej_20231023_almahrah', 'Tej', 'NI', '20231023', 'almahrah_yem', 16.2, 52.3, 'Arabian Sea western boundary surge'),
    _evt('NI_biparjoy_20230615_kutch', 'Biparjoy', 'NI', '20230615', 'kutch_guj_ind', 23.1, 68.7, 'Eastern Arabian Sea macro-tidal Gulf of Kutch surge'),
    _evt('NI_mocha_20230514_rakhine', 'Mocha', 'NI', '20230514', 'sittwe_rakhine_mmr', 20.1, 92.9, 'Cat-5 Eastern Bay of Bengal west-facing coast surge'),
    _evt('NI_sitrang_20221024_barisal', 'Sitrang', 'NI', '20221024', 'tinkona_barisal_bgd', 22.0, 90.4, 'Cyclonic Storm northern Bay of Bengal funnel surge'),
    _evt('NI_tide_20240115_odisha', 'CalmTide_BoB', 'NI', '20240115', 'odisha_ind', 20.0, 86.0, 'Winter calm semi-diurnal tide baseline', True),
    _evt('NI_tide_20230112_odisha', 'CalmTide_Legacy', 'NI', '20230112', 'odisha_ind', 20.0, 86.0, 'Existing local calm astronomical tide baseline cube (non-cyclone)', True),

    # --- 5. South Indian Ocean (SI - Southern Hemisphere, f < 0) ---
    _evt('SI_chido_20241214_mayotte', 'Chido', 'SI', '20241214', 'mayotte_moz_chan', -12.9, 45.1, 'Mozambique Channel intense cyclone surge (SH)'),
    _evt('SI_belal_20240115_reunion', 'Belal', 'SI', '20240115', 'reunion_isl_fra', -21.1, 55.5, 'Volcanic steep island surge in Southern Hemisphere'),
    _evt('SI_ilsa_20230413_pilbara', 'Ilsa', 'SI', '20230413', 'pardoo_wa_aus', -20.1, 119.6, 'Cat-5 NW Australia macro-tidal shelf surge (SH)'),
    _evt('SI_freddy_20230311_quelimane', 'Freddy_II', 'SI', '20230311', 'quelimane_moz', -18.0, 36.9, 'Sofala Bank shallow shelf extreme SH surge'),
    _evt('SI_freddy_20230224_vilankulo', 'Freddy_I', 'SI', '20230224', 'beira_vilankulo_moz', -21.2, 35.2, 'First Mozambique landfall surge (SH)'),
    _evt('SI_emnati_20220222_madagascar', 'Emnati', 'SI', '20220222', 'manakara_mdg', -22.1, 48.0, 'East-facing Madagascar coast surge (SH)'),
    _evt('SI_batsirai_20220205_madagascar', 'Batsirai', 'SI', '20220205', 'mananjary_mdg', -21.3, 48.3, 'Cat-4 Indian Ocean swell + surge (SH)'),
    _evt('SI_tide_20240610_broome', 'CalmTide_WA', 'SI', '20240610', 'broome_wa_aus', -18.0, 122.2, 'Southern Hemisphere 9m macro-tidal spring baseline', True),

    # --- 6. South Pacific & Australian Region (SP - SH + +/-180 Antimeridian) ---
    _evt('SP_kirrily_20240125_townsville', 'Kirrily', 'SP', '20240125', 'townsville_qld_aus', -19.2, 147.0, 'Great Barrier Reef lagoon cyclone surge (SH)'),
    _evt('SP_jasper_20231213_cairns', 'Jasper', 'SP', '20231213', 'cairns_qld_aus', -16.6, 145.6, 'Coral Sea shelf cyclone surge (SH)'),
    _evt('SP_lola_20231024_vanuatu', 'Lola', 'SP', '20231024', 'pentecost_vut', -15.8, 168.2, 'Cat-5 South Pacific archipelago surge (SH)'),
    _evt('SP_kevin_20230304_fiji_dateline', 'Kevin_Dateline', 'SP', '20230304', 'suva_taveuni_fji', -17.8, 179.2, 'Antimeridian-straddling [177.2, 181.2] SH surge'),
    _evt('SP_gabrielle_20230213_nz', 'Gabrielle', 'SP', '20230213', 'hawkesbay_nzl', -39.3, 177.2, 'Mid-latitude Southern Hemisphere extratropical surge'),
    _evt('SP_cody_20220110_fiji', 'Cody', 'SP', '20220110', 'viti_levu_fji', -17.8, 177.9, 'Fiji reef-lagoon surge near 180E'),
    _evt('SP_tide_20240408_tonga_dateline', 'CalmTide_Dateline', 'SP', '20240408', 'nukualofa_ton', -21.1, -175.2, 'West-of-dateline Tonga Trench calm tide baseline', True),
    _evt('SP_tide_20230720_auckland', 'CalmTide_NZ', 'SP', '20230720', 'hauraki_nzl', -36.8, 175.0, 'Southern Hemisphere mid-lat semi-diurnal baseline', True),
)


def get_catalog_events(basins: list[str] | None = None, include_baselines: bool = True, max_events: int | None = None) -> list[StormEvent]:
    """Returns curated + any cached IBTrACS global storm events, optionally filtered by WMO basin."""

    events = list(GLOBAL_SEED_CATALOG)

    if IBTRACS_CACHE_PATH.exists():
        try:
            raw_cached = json.loads(IBTRACS_CACHE_PATH.read_text())
            existing_ids = {e.event_id for e in events}

            for item in raw_cached:
                if item['event_id'] not in existing_ids:
                    patch = DomainPatch(
                        patch_id = item['patch_id'],
                        center_lat = float(item['center_lat']),
                        center_lon = float(item['center_lon']),
                        span_deg = float(item.get('span_deg', DEFAULT_SPAN_DEG)),
                        resolution = int(item.get('resolution', GRID_RES))
                    )
                    events.append(StormEvent(
                        event_id = item['event_id'],
                        storm_name = item['storm_name'],
                        basin = item['basin'],
                        date_str = item['date_str'],
                        patch = patch,
                        category_note = item.get('category_note', 'IBTrACS synced'),
                        is_baseline = bool(item.get('is_baseline', False))
                    ))
        except Exception as e:
            logging.warning(f"Ignoring unreadable IBTrACS cache ({e}).")

    if basins:
        allowed = {b.upper() for b in basins}
        events = [e for e in events if e.basin.upper() in allowed]

    if not include_baselines:
        events = [e for e in events if not e.is_baseline]

    if max_events is not None and len(events) > max_events:
        # Interleave across basins so even small subsets (e.g. max_events = 12) cover all 6 global basins & both hemispheres
        by_basin: dict[str, list[StormEvent]] = {}

        for ev in events:
            by_basin.setdefault(ev.basin, []).append(ev)

        interleaved: list[StormEvent] = []
        basin_keys = sorted(by_basin.keys())
        idx = 0

        while len(interleaved) < max_events:
            added_any = False

            for bk in basin_keys:
                if idx < len(by_basin[bk]) and len(interleaved) < max_events:
                    interleaved.append(by_basin[bk][idx])
                    added_any = True

            if not added_any:
                break

            idx += 1

        return interleaved

    return events


def find_event(query: str) -> StormEvent | None:
    """Finds a StormEvent by exact/partial event_id, storm_name, or legacy YYYYMMDD date tag."""

    q = query.strip().lower()
    events = get_catalog_events()

    for ev in events:
        if ev.event_id.lower() == q:

            return ev

    for ev in events:
        if ev.storm_name.lower() == q or ev.date_str == q or q in ev.event_id.lower():

            return ev

    return None


def sync_ibtracs_catalog(min_wind_kt: float = 50.0, max_dist_land_km: float = 150.0, min_year: int = 2021, max_new: int = 40) -> list[StormEvent]:
    """
        Streams NOAA's IBTrACS v04r01 last-3-years global best-track CSV, snaps coastal-approaching storms to their peak near-land DomainPatch, & caches them locally.
    """

    logging.info(f"Fetching NOAA IBTrACS global cyclone archive from {IBTRACS_LAST3Y_URL}...")

    resp = requests.get(IBTRACS_LAST3Y_URL, timeout = 90)
    resp.raise_for_status()

    df = pd.read_csv(io.StringIO(resp.text), skiprows = [1], low_memory = False)

    for col in ('LAT', 'LON', 'USA_WIND', 'WMO_WIND', 'DIST2LAND'):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors = 'coerce')

    df['WIND_KT'] = df['USA_WIND'].fillna(df['WMO_WIND']).fillna(0.0)
    df['ISO_DT'] = pd.to_datetime(df['ISO_TIME'], errors = 'coerce')
    df = df.dropna(subset = ['LAT', 'LON', 'ISO_DT'])
    df = df[(df['ISO_DT'].dt.year >= min_year) & (df['WIND_KT'] >= min_wind_kt) & (df['DIST2LAND'] <= max_dist_land_km)]

    new_events: list[StormEvent] = []
    serialized = []

    for sid, grp in df.groupby('SID'):
        peak_row = grp.sort_values('WIND_KT', ascending = False).iloc[0]
        basin = str(peak_row.get('BASIN', 'WP')).strip().upper()
        if basin not in WMO_BASINS:
            basin = 'SP' if float(peak_row['LAT']) < 0 and float(peak_row['LON']) > 130 else ('SI' if float(peak_row['LAT']) < 0 else 'NA')

        name = str(peak_row.get('NAME', 'UNNAMED')).strip().title()
        if name in ('Unnamed', 'Not_Named', 'Nan', ''):
            name = f"TC_{str(sid)[-5:]}"

        dt: datetime = peak_row['ISO_DT'].to_pydatetime()
        date_str = dt.strftime('%Y%m%d')
        lat = round(float(peak_row['LAT'])*4.0)/4.0
        lon = canonical_lon(round(float(peak_row['LON'])*4.0)/4.0)
        patch_id = slugify_coords(lat, lon)
        safe_name = ''.join(ch for ch in name.lower() if ch.isalnum())[:14] or 'storm'
        event_id = f"{basin}_{safe_name}_{date_str}_{str(sid)[-4:].lower()}"

        ev = _evt(
            event_id = event_id,
            name = name,
            basin = basin,
            date_str = date_str,
            patch_id = patch_id,
            lat = lat,
            lon = lon,
            note = f"IBTrACS peak coastal approach ({peak_row['WIND_KT']:.0f} kt)"
        )
        new_events.append(ev)
        serialized.append(ev.to_metadata())

        if len(new_events) >= max_new:
            break

    IBTRACS_CACHE_PATH.write_text(json.dumps(serialized, indent = 2))
    logging.info(f"Synced & cached {len(new_events)} coastal cyclone event(s) from NOAA IBTrACS -> {IBTRACS_CACHE_PATH.name}")

    return new_events


def infer_file_basin_and_hemisphere(nc_path: Path) -> tuple[str, str]:
    """Reads (basin, hemisphere) from filename prefix or NetCDF global attributes."""

    stem = nc_path.stem.replace('structured_surge_', '').replace('unstructured_surge_', '')
    prefix = stem.split('_')[0].upper()

    try:
        with xr.open_dataset(nc_path, engine = 'h5netcdf') as ds:
            patch = DomainPatch.from_dataset(ds)
            basin = str(ds.attrs.get('basin', prefix if prefix in WMO_BASINS else 'NI')).upper()

            return basin, patch.hemisphere
    except Exception:
        hemi = 'SH' if prefix in ('SI', 'SP') else 'NH'
        basin = prefix if prefix in WMO_BASINS else 'NI'

        return basin, hemi


def stratified_train_val_split(tensor_paths: list[Path], val_fraction: float = 0.2) -> tuple[list[Path], list[Path]]:
    """
        Splits structured storm tensors into train & held-out validation sets stratified across Northern & Southern Hemispheres & WMO basins.
    """

    paths = sorted(tensor_paths)
    n = len(paths)

    if n <= 1:

        return paths, []

    if n < 4:

        return paths[:-1], [paths[-1]]

    buckets: dict[str, list[Path]] = {}

    for p in paths:
        basin, hemi = infer_file_basin_and_hemisphere(p)
        buckets.setdefault(f"{hemi}_{basin}", []).append(p)

    train_files: list[Path] = []
    val_files: list[Path] = []

    for _, group in sorted(buckets.items()):
        if len(group) >= 2:
            n_val = max(1, int(round(len(group)*val_fraction)))
            n_val = min(n_val, len(group) - 1)
            train_files.extend(group[:-n_val])
            val_files.extend(group[-n_val:])
        else:
            train_files.extend(group)

    if not val_files:
        val_files.append(train_files.pop(-1))

    return sorted(train_files), sorted(val_files)


def _canonical_token(basin: str, raw_name: str, year: str) -> str:
    clean = raw_name.strip().lower()
    clean = re.sub(r'_(?:i|ii|iii|iv|ex|dateline)$', '', clean)
    clean = re.sub(r'[^a-z0-9]', '', clean)
    if clean.startswith('calmtide') or clean == 'tide':
        clean = 'calmtide'
    return f"{basin.upper()}_{clean}_{year}"


def resolve_canonical_storm_group(nc_path: Path) -> dict:
    """
        Resolves any structured/unstructured simulation file to a canonical storm group ID,
        collapsing multi-landfall suffixes & legacy aliases and flagging unresolved files.
    """

    nc_path = Path(nc_path)
    stem = nc_path.stem.replace('structured_surge_', '').replace('unstructured_surge_', '')
    attrs = {}
    if nc_path.exists():
        try:
            with xr.open_dataset(nc_path, engine = 'h5netcdf') as ds:
                attrs = dict(ds.attrs)
        except Exception:
            attrs = {}

    patch_id = str(attrs.get('patch_id', ''))
    event_id_attr = str(attrs.get('event_id', '')).strip()
    storm_name_attr = str(attrs.get('storm_name', '')).strip()
    basin_attr = str(attrs.get('basin', '')).strip().upper()
    date_attr = str(attrs.get('date_str', '')).strip()

    catalog = get_catalog_events()
    by_id = {ev.event_id: ev for ev in catalog}
    by_date_patch = {(ev.date_str, ev.patch.patch_id): ev for ev in catalog}

    if event_id_attr in by_id:
        ev = by_id[event_id_attr]
        return {
            'path': nc_path,
            'file': nc_path.name,
            'canonical_storm_id': _canonical_token(ev.basin, ev.storm_name, ev.date_str[:4]),
            'catalog_event_id': ev.event_id,
            'basin': ev.basin,
            'hemisphere': ev.hemisphere,
            'is_baseline': ev.is_baseline,
            'resolution_status': 'resolved_exact_catalog',
        }

    if stem in by_id:
        ev = by_id[stem]
        return {
            'path': nc_path,
            'file': nc_path.name,
            'canonical_storm_id': _canonical_token(ev.basin, ev.storm_name, ev.date_str[:4]),
            'catalog_event_id': ev.event_id,
            'basin': ev.basin,
            'hemisphere': ev.hemisphere,
            'is_baseline': ev.is_baseline,
            'resolution_status': 'resolved_exact_catalog',
        }

    if (stem, patch_id) in by_date_patch:
        ev = by_date_patch[(stem, patch_id)]
        return {
            'path': nc_path,
            'file': nc_path.name,
            'canonical_storm_id': _canonical_token(ev.basin, ev.storm_name, ev.date_str[:4]),
            'catalog_event_id': ev.event_id,
            'basin': ev.basin,
            'hemisphere': ev.hemisphere,
            'is_baseline': ev.is_baseline,
            'resolution_status': 'resolved_legacy_alias',
        }

    m = re.match(r'^([A-Z]{2})_([a-zA-Z0-9]+)_(\d{8})(?:_.*)?$', stem)
    if m:
        basin, sname, yyyymmdd = m.group(1), m.group(2), m.group(3)
        hemi = 'SH' if basin in ('SI', 'SP') else 'NH'
        is_base = bool(int(attrs.get('is_baseline', 1 if sname.lower().startswith('tide') else 0)))
        return {
            'path': nc_path,
            'file': nc_path.name,
            'canonical_storm_id': _canonical_token(basin, sname, yyyymmdd[:4]),
            'catalog_event_id': stem,
            'basin': basin,
            'hemisphere': hemi,
            'is_baseline': is_base,
            'resolution_status': 'resolved_parsed_id',
        }

    if storm_name_attr and basin_attr and len(date_attr) >= 4:
        hemi = 'SH' if basin_attr in ('SI', 'SP') else 'NH'
        is_base = bool(int(attrs.get('is_baseline', 0)))
        return {
            'path': nc_path,
            'file': nc_path.name,
            'canonical_storm_id': _canonical_token(basin_attr, storm_name_attr, date_attr[:4]),
            'catalog_event_id': event_id_attr or stem,
            'basin': basin_attr,
            'hemisphere': hemi,
            'is_baseline': is_base,
            'resolution_status': 'resolved_attrs',
        }

    basin_fb, hemi_fb = infer_file_basin_and_hemisphere(nc_path) if nc_path.exists() else ('UNKNOWN', 'UNKNOWN')
    return {
        'path': nc_path,
        'file': nc_path.name,
        'canonical_storm_id': f"UNRESOLVED_{stem}",
        'catalog_event_id': None,
        'basin': basin_fb,
        'hemisphere': hemi_fb,
        'is_baseline': False,
        'resolution_status': 'unresolved',
    }


def split_by_canonical_storm_id(
    tensor_paths: list[Path],
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
    exclude_unresolved: bool = True,
) -> tuple[list[Path], list[Path], list[Path], dict]:
    """
        Splits simulation tensors into disjoint (train, val, test) sets grouped strictly by
        canonical_storm_id before windowing, preventing storm leakage across splits.
    """

    paths = sorted(Path(p) for p in tensor_paths)
    groups: dict[str, list[dict]] = {}
    unresolved_files: list[str] = []

    for p in paths:
        info = resolve_canonical_storm_group(p)
        if info['resolution_status'] == 'unresolved':
            unresolved_files.append(info['file'])
            if exclude_unresolved:
                raise ValueError(f"Unresolved canonical storm ID for '{info['file']}'; cannot guarantee leak-free split.")
        groups.setdefault(info['canonical_storm_id'], []).append(info)

    group_keys = sorted(groups.keys())
    n_groups = len(group_keys)

    if n_groups == 0:
        return [], [], [], {'canonical_groups': {}, 'train_ids': [], 'val_ids': [], 'test_ids': [], 'unresolved_files': unresolved_files}

    if n_groups == 1:
        g0 = group_keys[0]
        train_files = sorted(x['path'] for x in groups[g0])
        return train_files, [], [], {
            'canonical_groups': {g0: [x['file'] for x in groups[g0]]},
            'train_ids': [g0],
            'val_ids': [],
            'test_ids': [],
            'unresolved_files': unresolved_files,
        }

    if n_groups == 2:
        g0, g1 = group_keys
        train_files = sorted(x['path'] for x in groups[g0])
        val_files = sorted(x['path'] for x in groups[g1])
        return train_files, val_files, [], {
            'canonical_groups': {k: [x['file'] for x in groups[k]] for k in group_keys},
            'train_ids': [g0],
            'val_ids': [g1],
            'test_ids': [],
            'unresolved_files': unresolved_files,
        }

    # Group by (hemisphere, basin, is_baseline) for stratified allocation of canonical storm groups
    buckets: dict[str, list[str]] = {}
    for cid in group_keys:
        rep = groups[cid][0]
        b_key = f"{rep['hemisphere']}_{rep['basin']}_{int(rep['is_baseline'])}"
        buckets.setdefault(b_key, []).append(cid)

    ordered_groups: list[str] = []
    bucket_keys = sorted(buckets.keys())
    idx = 0
    while len(ordered_groups) < n_groups:
        for bk in bucket_keys:
            if idx < len(buckets[bk]):
                ordered_groups.append(buckets[bk][idx])
        idx += 1

    n_val = max(1, int(round(n_groups * val_fraction))) if val_fraction > 0 else 0
    n_test = max(1, int(round(n_groups * test_fraction))) if test_fraction > 0 else 0
    while (n_val + n_test) >= n_groups:
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        elif n_test == 1 and n_groups <= 2:
            n_test = 0
        else:
            break

    n_train = n_groups - n_val - n_test
    train_ids = ordered_groups[:n_train]
    val_ids = ordered_groups[n_train:n_train + n_val]
    test_ids = ordered_groups[n_train + n_val:]

    assert not (set(train_ids) & set(val_ids))
    assert not (set(train_ids) & set(test_ids))
    assert not (set(val_ids) & set(test_ids))

    train_files = sorted(x['path'] for cid in train_ids for x in groups[cid])
    val_files = sorted(x['path'] for cid in val_ids for x in groups[cid])
    test_files = sorted(x['path'] for cid in test_ids for x in groups[cid])

    return train_files, val_files, test_files, {
        'canonical_groups': {k: [x['file'] for x in groups[k]] for k in group_keys},
        'train_ids': train_ids,
        'val_ids': val_ids,
        'test_ids': test_ids,
        'unresolved_files': unresolved_files,
    }


if __name__ == '__main__':
    if '--sync-ibtracs' in sys.argv:
        sync_ibtracs_catalog()

    catalog = get_catalog_events()
    nh_cnt = sum(1 for e in catalog if e.hemisphere == 'NH')
    sh_cnt = sum(1 for e in catalog if e.hemisphere == 'SH')
    anti_cnt = sum(1 for e in catalog if e.patch.crosses_antimeridian)
    basin_counts = {b: sum(1 for e in catalog if e.basin == b) for b in WMO_BASINS}

    logging.info(f"Global Catalog Ready: {len(catalog)} total events | NH: {nh_cnt} | SH: {sh_cnt} | Antimeridian: {anti_cnt} | Basins: {basin_counts}")
