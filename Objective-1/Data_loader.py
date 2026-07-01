import os
import glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling as RS
from rasterio.transform import rowcol
from collections import defaultdict
from datetime import datetime

from gap_filling import spatiotemporal_idw

PATCH_SIZE = 7
WINDOW = 7
INSAT_NODATA = -999.0

CITY_STATIONS = {
    'delhi': {
        'Alipur': (28.8153, 77.1531),
        'Anand Vihar': (28.6468, 77.3151),
        'Ashok Vihar': (28.6953, 77.1817),
        'Aya Nagar': (28.4709, 77.1398),
        'Bawana': (28.7762, 77.0512),
        'Burari Crossing': (28.7257, 77.2012),
        'CRRI Mathura Road': (28.5512, 77.2730),
        'Chandni Chowk': (28.6506, 77.2303),
        'DTU': (28.7500, 77.1109),
        'Dr Karni Singh Shooting Range': (28.4951, 77.2629),
        'Dwarka Sector 8': (28.5712, 77.0726),
        'IGI Airport (T3)': (28.5627, 77.1180),
        'IHBAS, Dilshad Garden': (28.6810, 77.3055),
        'ITO': (28.6304, 77.2495),
        'Jahangirpuri': (28.7295, 77.1646),
        'Jawaharlal Nehru Stadium': (28.5825, 77.2334),
        'Lodhi Road (IMD)': (28.5918, 77.2273),
        'Major Dhyan Chand Stadium': (28.6118, 77.2375),
        'Mandir Marg': (28.6364, 77.2010),
        'Mundka': (28.6810, 77.0772),
        'NSIT Dwarka': (28.6090, 77.0322),
        'Najafgarh': (28.6096, 76.9789),
        'Narela': (28.8226, 77.0921),
        'Nehru Nagar': (28.5651, 77.2503),
        'North Campus, DU': (28.6975, 77.2110),
        'Okhla Phase 2': (28.5309, 77.2719),
        'Patparganj': (28.6232, 77.2880),
        'Punjabi Bagh': (28.6740, 77.1320),
        'Pusa': (28.6394, 77.1463),
        'R K Puram': (28.5633, 77.1868),
        'Rohini': (28.7325, 77.1201),
        'Shadipur': (28.6514, 77.1473),
        'Sirifort': (28.5504, 77.2159),
        'Sonia Vihar': (28.7104, 77.2506),
        'Sri Aurobindo Marg': (28.5504, 77.1990),
        'Vivek Vihar': (28.6722, 77.3151),
        'Wazirpur': (28.6997, 77.1600),
    },
    'agra': {
        'Manoharpur': (27.237110, 78.019360),
        'Rohta': (27.106972, 78.000111),
        'Sanjay Palace': (27.198658, 78.005981),
        'Sector-3B Avas Vikas Colony': (27.194120, 77.962370),
        'Shahjahan Garden': (27.169338, 78.035820),
        'Shastripuram': (27.198620, 77.920660),
    }
}

TRAIN_CITIES = ['delhi']
TEST_CITY = 'agra'


def parse_insat_date(fname):
    try:
        parts = os.path.basename(fname).split('_')
        return datetime.strptime(parts[1], '%d%b%Y').strftime('%Y-%m-%d')
    except:
        return None


def build_insat_daily(city_insat_folder):
    all_files = sorted(glob.glob(os.path.join(city_insat_folder, '*.tif')))
    by_date = defaultdict(list)
    for f in all_files:
        d = parse_insat_date(f)
        if d:
            by_date[d].append(f)

    daily = {}
    for date, files in sorted(by_date.items()):
        arrays, transform = [], None
        for f in files:
            with rasterio.open(f) as src:
                data = src.read(1).astype(np.float32)
                data[data == INSAT_NODATA] = np.nan
                data[data < 0] = np.nan
                data[data > 5] = np.nan
                arrays.append(data)
                if transform is None:
                    transform = src.transform
        if not arrays:
            continue
        stacked = np.stack(arrays, axis=0)
        daily_aod = np.nanmedian(stacked, axis=0)
        daily[date] = (daily_aod, transform)
    return daily


def load_multiband_daily(city_folder):
    all_files = sorted(glob.glob(os.path.join(city_folder, '*.tif')))
    daily = {}
    for f in all_files:
        base = os.path.basename(f).replace('.tif', '')
        date_str = base.split('_')[-1]
        try:
            datetime.strptime(date_str, '%Y-%m-%d')
        except:
            continue
        with rasterio.open(f) as src:
            data = src.read().astype(np.float32)
            data = np.transpose(data, (1, 2, 0))
            transform = src.transform
        daily[date_str] = (data, transform)
    return daily


def load_all_cities(base_folder, cities):
    insat_all = {}
    sentinel_all = {}
    era5_all = {}

    for city in cities:
        print(f"\n  Loading {city.upper()}...")
        insat_all[city] = build_insat_daily(
            os.path.join(base_folder, 'insat', city))
        sentinel_all[city] = load_multiband_daily(
            os.path.join(base_folder, 'sentinel', city))
        era5_all[city] = load_multiband_daily(
            os.path.join(base_folder, 'era5', city))

        common = (set(insat_all[city]) &
                  set(sentinel_all[city]) &
                  set(era5_all[city]))
        print(f"    INSAT={len(insat_all[city])}  "
              f"Sentinel={len(sentinel_all[city])}  "
              f"ERA5={len(era5_all[city])}  "
              f"Common={len(common)}")

    return insat_all, sentinel_all, era5_all


def resample_insat(insat_array, insat_transform,
                    sentinel_shape, sentinel_transform):
    H, W = sentinel_shape
    resampled = np.zeros((H, W), dtype=np.float32)
    reproject(
        source=insat_array,
        destination=resampled,
        src_transform=insat_transform,
        dst_transform=sentinel_transform,
        src_crs='EPSG:4326',
        dst_crs='EPSG:4326',
        resampling=RS.bilinear
    )
    return resampled


def extract_patch(data, transform, lat, lon, patch_size, jitter_px=0, rng=None):
    half = patch_size // 2
    try:
        cr, cc = rowcol(transform, lon, lat)
    except:
        return None

    if jitter_px > 0:
        if rng is None:
            rng = np.random
        cr += int(rng.randint(-jitter_px, jitter_px + 1))
        cc += int(rng.randint(-jitter_px, jitter_px + 1))

    if data.ndim == 2:
        H, W = data.shape
        r0, r1 = cr - half, cr + half + 1
        c0, c1 = cc - half, cc + half + 1
        if r0 < 0 or r1 > H or c0 < 0 or c1 > W:
            return None
        patch = data[r0:r1, c0:c1][:, :, np.newaxis]
    else:
        H, W, C = data.shape
        r0, r1 = cr - half, cr + half + 1
        c0, c1 = cc - half, cc + half + 1
        if r0 < 0 or r1 > H or c0 < 0 or c1 > W:
            return None
        patch = data[r0:r1, c0:c1, :]

    return patch.astype(np.float32)


def build_patch_dataset(insat_all, sentinel_all, era5_all,
                         cpcb_df, cities, patch_size, window,
                         jitter_px=0, jitter_seed=0):
    print(f"\nBuilding patches for: {cities}"
          + (f"  (jitter=±{jitter_px}px)" if jitter_px else ""))
    jitter_rng = np.random.RandomState(jitter_seed)

    cpcb_df = cpcb_df.copy()
    cpcb_df['date'] = pd.to_datetime(cpcb_df['date'])
    cpcb_df = cpcb_df.sort_values(['station', 'date']).reset_index(drop=True)
    cpcb_df['year'] = cpcb_df['date'].dt.year

    for col in ['pm2.5', 'pm10']:
        cpcb_df[col] = (cpcb_df
                         .groupby(['station', 'year'])[col]
                         .transform(lambda x: x.ffill()))

    for col in ['pm2.5', 'pm10']:
        station_medians = cpcb_df.groupby('station')[col].transform('median')
        cpcb_df[col] = cpcb_df[col].fillna(station_medians)

    for col in ['pm2.5', 'pm10']:
        cpcb_df[col] = cpcb_df[col].fillna(cpcb_df[col].median())

    before = len(cpcb_df)
    cpcb_df = cpcb_df.dropna(subset=['pm2.5']).reset_index(drop=True)
    dropped = before - len(cpcb_df)
    if dropped > 0:
        print(f"  Dropped {dropped} rows with unfillable pm2.5 NaN")

    cpcb_df['date'] = cpcb_df['date'].dt.strftime('%Y-%m-%d')
    cpcb_df = cpcb_df.drop(columns=['year'])

    cpcb_lookup = {}
    for _, row in cpcb_df.iterrows():
        cpcb_lookup[(row['date'], row['station'])] = (
            row['pm2.5'], row['pm10']
        )

    X_insat_all, X_sentinel_all, X_era5_all = [], [], []
    y_all, meta_all = [], []

    for city in cities:
        stations = CITY_STATIONS[city]

        common = sorted(
            set(insat_all[city]) &
            set(sentinel_all[city]) &
            set(era5_all[city])
        )
        if not common:
            print(f"    No common dates for {city} — skipping")
            continue

        ref_data, ref_tf = sentinel_all[city][common[0]]
        sentinel_shape = ref_data.shape[:2]

        station_patches = {s: {} for s in stations}

        for date in common:
            insat_arr, insat_tf = insat_all[city][date]
            sentinel_arr, sentinel_tf = sentinel_all[city][date]
            era5_arr, era5_tf = era5_all[city][date]

            insat_res = resample_insat(
                insat_arr, insat_tf, sentinel_shape, sentinel_tf
            )

            for station, (lat, lon) in stations.items():
                pi = extract_patch(insat_res, sentinel_tf, lat, lon, patch_size,
                                    jitter_px=jitter_px, rng=jitter_rng)
                ps = extract_patch(sentinel_arr, sentinel_tf, lat, lon, patch_size,
                                    jitter_px=jitter_px, rng=jitter_rng)
                pe = extract_patch(era5_arr, era5_tf, lat, lon, patch_size,
                                    jitter_px=jitter_px, rng=jitter_rng)

                if pi is None or ps is None or pe is None:
                    continue

                station_patches[station][date] = {
                    'insat': pi, 'sentinel': ps, 'era5': pe
                }

        for station in stations:
            dates_avail = sorted(station_patches[station].keys())
            if len(dates_avail) < window + 1:
                continue

            blocks, cur = [], [dates_avail[0]]
            for i in range(1, len(dates_avail)):
                d0 = datetime.strptime(dates_avail[i - 1], '%Y-%m-%d')
                d1 = datetime.strptime(dates_avail[i], '%Y-%m-%d')
                if (d1 - d0).days <= 3:
                    cur.append(dates_avail[i])
                else:
                    if len(cur) > window:
                        blocks.append(cur)
                    cur = [dates_avail[i]]
            if len(cur) > window:
                blocks.append(cur)

            for block in blocks:
                last_label_val = None
                stale_run = 0
                for i in range(len(block) - window + 1):
                    target_date = block[i + window - 1]
                    label = cpcb_lookup.get((target_date, station))
                    if label is None or np.isnan(label[0]):
                        continue

                    MAX_STALE_REPEATS = 3
                    if last_label_val is not None and label[0] == last_label_val:
                        stale_run += 1
                        if stale_run >= MAX_STALE_REPEATS:
                            continue
                    else:
                        stale_run = 0
                    last_label_val = label[0]

                    wi = np.stack([
                        station_patches[station][block[i + t]]['insat']
                        for t in range(window)
                    ], axis=0)
                    ws = np.stack([
                        station_patches[station][block[i + t]]['sentinel']
                        for t in range(window)
                    ], axis=0)
                    we = np.stack([
                        station_patches[station][block[i + t]]['era5']
                        for t in range(window)
                    ], axis=0)

                    wi = spatiotemporal_idw(
                        wi, nan_threshold=0.50,
                        alpha=1.0, beta=0.5
                    )
                    ws = spatiotemporal_idw(
                        ws, nan_threshold=0.50,
                        alpha=1.0, beta=0.5
                    )

                    if wi is None or ws is None:
                        continue

                    we = np.nan_to_num(we, nan=0.0)

                    X_insat_all.append(wi)
                    X_sentinel_all.append(ws)
                    X_era5_all.append(we)
                    y_all.append(list(label))
                    meta_all.append({
                        'date': target_date,
                        'station': station,
                        'city': city
                    })

    X_insat = np.array(X_insat_all, dtype=np.float32)
    X_sentinel = np.array(X_sentinel_all, dtype=np.float32)
    X_era5 = np.array(X_era5_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.float32)
    meta = pd.DataFrame(meta_all)

    print(f"\n  X_insat    : {X_insat.shape}")
    print(f"  X_sentinel : {X_sentinel.shape}")
    print(f"  X_era5     : {X_era5.shape}")
    print(f"  y          : {y.shape}")
    print(f"  Cities breakdown:")
    print(meta['city'].value_counts().to_string())

    return X_insat, X_sentinel, X_era5, y, meta
