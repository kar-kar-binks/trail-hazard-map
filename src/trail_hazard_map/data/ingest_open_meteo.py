import json
import math
import time

import pandas as pd
import requests

from trail_hazard_map.data.config_regions import WEATHER_ANCHORS_WORLD
from trail_hazard_map.data.config_swiss import OPEN_METEO_ARCHIVE, PROCESSED, RAW
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research"
DAILY_VARS = (
    "temperature_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "weathercode",
)

WEATHER_ANCHORS = WEATHER_ANCHORS_WORLD


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _cell(lat, lon, precision=0.25):
    """Map a point to the nearest fixed weather anchor (precision kept for API compat)."""
    if lat is None or lon is None or (isinstance(lat, float) and math.isnan(lat)):
        return None, None
    best = None
    best_d = 1e18
    for alat, alon, _name in WEATHER_ANCHORS:
        d = (float(lat) - alat) ** 2 + (float(lon) - alon) ** 2
        if d < best_d:
            best_d = d
            best = (alat, alon)
    return best


def _daily_frame(body, lat_c, lon_c):
    daily = body.get("daily") or {}
    if not daily.get("time"):
        return None
    frame = pd.DataFrame(daily).rename(columns={"time": "date"})
    frame["date"] = pd.to_datetime(frame["date"])
    frame["lat_cell"] = lat_c
    frame["lon_cell"] = lon_c
    return frame


def _get_with_retry(session, params, retries=8):
    last = None
    for attempt in range(retries):
        r = session.get(OPEN_METEO_ARCHIVE, params=params, timeout=120)
        if r.status_code != 429:
            r.raise_for_status()
            return r
        last = r
        wait = min(120, 5 * (2 ** attempt))
        print(f"  Open-Meteo 429; sleeping {wait}s")
        time.sleep(wait)
    last.raise_for_status()
    return last


def fetch_daily_weather(points_dates: pd.DataFrame, force=False, precision=0.25):
    ensure_dirs()
    raw_dir = RAW / "open_meteo"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED / "open_meteo_daily.parquet"
    empty_cols = [
        "date",
        "lat_cell",
        "lon_cell",
        "temperature_2m_mean",
        "precipitation_sum",
        "rain_sum",
        "snowfall_sum",
        "weathercode",
    ]

    if points_dates is None or len(points_dates) == 0:
        if not out_parquet.exists():
            write_table(pd.DataFrame(columns=empty_cols), out_parquet)
        return out_parquet

    work = points_dates.dropna(subset=["lat", "lon", "date"]).copy()
    work["date"] = pd.to_datetime(work["date"], utc=True, errors="coerce")
    work = work.dropna(subset=["date"])
    work["date"] = work["date"].dt.tz_localize(None).dt.normalize()
    cells = [_cell(r.lat, r.lon) for r in work.itertuples()]
    work["lat_cell"] = [c[0] for c in cells]
    work["lon_cell"] = [c[1] for c in cells]
    work = work.dropna(subset=["lat_cell", "lon_cell"])
    needed = work[["date", "lat_cell", "lon_cell"]].drop_duplicates()

    existing = pd.DataFrame(columns=empty_cols)
    if out_parquet.exists():
        try:
            existing = pd.read_parquet(out_parquet)
            existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()
        except Exception:
            existing = pd.DataFrame(columns=empty_cols)

    session = _session()
    frames = []
    # One request per anchor covering the full needed date span for that anchor.
    for lat_c, lon_c in needed.groupby(["lat_cell", "lon_cell"]).groups.keys():
        g = needed[(needed["lat_cell"] == lat_c) & (needed["lon_cell"] == lon_c)]
        dmin = g["date"].min().date().isoformat()
        dmax = g["date"].max().date().isoformat()
        if len(existing):
            have = existing[(existing["lat_cell"] == lat_c) & (existing["lon_cell"] == lon_c)]
            if len(have):
                have_dates = set(have["date"].dt.normalize())
                need_dates = set(g["date"].dt.normalize())
                if need_dates.issubset(have_dates) and not force:
                    continue
        cache = raw_dir / f"anchor_{lat_c:.2f}_{lon_c:.2f}_{dmin}_{dmax}.json"
        try:
            if cache.exists() and not force and cache.stat().st_size > 2:
                body = json.loads(cache.read_text())
            else:
                params = {
                    "latitude": lat_c,
                    "longitude": lon_c,
                    "start_date": dmin,
                    "end_date": dmax,
                    "daily": ",".join(DAILY_VARS),
                    "timezone": "UTC",
                }
                print(f"Open-Meteo fetch anchor ({lat_c}, {lon_c}) {dmin}..{dmax}")
                r = _get_with_retry(session, params)
                body = r.json()
                cache.write_text(json.dumps(body))
                time.sleep(1.0)
            frame = _daily_frame(body, lat_c, lon_c)
            if frame is not None:
                frames.append(frame)
        except Exception as exc:
            print(f"Open-Meteo skip anchor ({lat_c}, {lon_c}): {exc}")
            continue

    new_rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=empty_cols)
    if len(new_rows):
        new_rows["date"] = pd.to_datetime(new_rows["date"]).dt.normalize()

    weather = pd.concat([existing, new_rows], ignore_index=True) if len(existing) or len(new_rows) else pd.DataFrame(columns=empty_cols)
    if len(weather):
        weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
        weather = weather.drop_duplicates(["date", "lat_cell", "lon_cell"], keep="last")

    write_table(weather, out_parquet)
    weather.to_csv(PROCESSED / "open_meteo_daily.csv", index=False)
    write_manifest(
        "open_meteo_daily",
        out=str(out_parquet),
        n_rows=len(weather),
        n_cells=int(weather[["lat_cell", "lon_cell"]].drop_duplicates().shape[0]) if len(weather) else 0,
        attribution="Open-Meteo.com Historical Weather API",
        anchors=",".join(a[2] for a in WEATHER_ANCHORS),
    )
    print(f"Open-Meteo wrote {len(weather)} daily rows")
    return out_parquet
