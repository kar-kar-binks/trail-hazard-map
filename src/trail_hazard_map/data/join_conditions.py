import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point

from trail_hazard_map.data.config_swiss import (
    AOI_NAME,
    C2C_NEAR_DAYS,
    C2C_NEAR_KM,
    PROCESSED,
    RAW,
    SLF_WARNINGREGION_API,
)
from trail_hazard_map.data.ingest_open_meteo import _cell, fetch_daily_weather

WX_CELL_PRECISION = 0.25
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research"


def _load_mapillary_times():
    candidates = [
        RAW / "mapillary" / f"{AOI_NAME}_on_foot_meta.json",
        RAW / "mapillary" / "mattertal_pilot_on_foot_meta.json",
        RAW / "mapillary" / "valais_on_foot_meta.json",
    ]
    times = {}
    for meta_path in candidates:
        if not meta_path.exists():
            continue
        rows = json.loads(meta_path.read_text())
        for r in rows:
            times[str(r["id"])] = r.get("captured_at")
    return times


def _attach_capture_times(gt: pd.DataFrame) -> pd.DataFrame:
    times = _load_mapillary_times()
    out = gt.copy()
    out["photo_id"] = out["photo_id"].astype(str)
    out["captured_at_ms"] = out["photo_id"].map(times)
    out["captured_at"] = pd.to_datetime(out["captured_at_ms"], unit="ms", utc=True, errors="coerce")
    out["capture_date"] = out["captured_at"].dt.tz_convert(None).dt.normalize()
    return out


def _assign_sectors(gt: pd.DataFrame, regions_path: Path) -> pd.DataFrame:
    out = gt.copy()
    if not regions_path.exists():
        out["slf_sector_id"] = pd.NA
        out["slf_sector_name"] = pd.NA
        return out
    regions = gpd.read_file(regions_path)
    if regions.crs is None:
        regions = regions.set_crs(4326)
    else:
        regions = regions.to_crs(4326)
    if "sector_id" in regions.columns:
        regions["sector_id"] = pd.to_numeric(regions["sector_id"], errors="coerce").astype("Int64")
    pts = gpd.GeoDataFrame(
        out.reset_index(drop=True),
        geometry=[Point(xy) for xy in zip(out["lon"], out["lat"])],
        crs=4326,
    )
    joined = gpd.sjoin(
        pts,
        regions[["sector_id", "sector_name", "geometry"]],
        how="left",
        predicate="within",
    )
    if "index_right" in joined.columns:
        joined = joined.drop(columns=["index_right"])
    joined = joined[~joined.index.duplicated(keep="first")]
    out["slf_sector_id"] = joined["sector_id"].values
    out["slf_sector_name"] = joined["sector_name"].values

    missing = out["slf_sector_id"].isna() & out["capture_date"].notna()
    if missing.any():
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        for idx in out.index[missing][:50]:
            row = out.loc[idx]
            date_str = pd.Timestamp(row["capture_date"]).date().isoformat()
            try:
                r = session.get(
                    f"{SLF_WARNINGREGION_API}/sector/findByLocWGS84",
                    params={"lat": float(row["lat"]), "lon": float(row["lon"]), "date": date_str},
                    timeout=30,
                )
                if r.status_code == 200:
                    body = r.json()
                    out.at[idx, "slf_sector_id"] = int(body["sector_id"])
                    out.at[idx, "slf_sector_name"] = body.get("sector_name")
            except Exception:
                continue
    return out


def _join_slf_danger(gt: pd.DataFrame, danger_path: Path, day_window=1) -> pd.DataFrame:
    out = gt.copy()
    out["slf_danger_level"] = np.nan
    out["slf_danger_elevation_m"] = np.nan
    out["slf_danger_date_delta_days"] = np.nan
    if not Path(danger_path).exists():
        return out
    danger = read_table(danger_path)
    danger["date"] = pd.to_datetime(danger["date"]).dt.normalize()
    danger["sector_id"] = pd.to_numeric(danger["sector_id"], errors="coerce").astype("Int64")
    keep = danger.sort_values("danger_level", ascending=False).drop_duplicates(
        ["date", "sector_id"], keep="first"
    )
    by_sector = {int(sid): g for sid, g in keep.groupby("sector_id") if pd.notna(sid)}
    for idx, row in out.iterrows():
        if pd.isna(row.get("capture_date")) or pd.isna(row.get("slf_sector_id")):
            continue
        sid = int(row["slf_sector_id"])
        g = by_sector.get(sid)
        if g is None or len(g) == 0:
            continue
        deltas = np.abs((g["date"] - row["capture_date"]).dt.days.to_numpy())
        j = int(np.argmin(deltas))
        if deltas[j] > day_window:
            continue
        hit = g.iloc[j]
        out.at[idx, "slf_danger_level"] = hit["danger_level"]
        out.at[idx, "slf_danger_elevation_m"] = hit.get("elevation_m")
        out.at[idx, "slf_danger_date_delta_days"] = float(deltas[j])
    return out


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _join_camptocamp(gt: pd.DataFrame, c2c_path: Path) -> pd.DataFrame:
    out = gt.copy()
    cols = [
        "c2c_document_id",
        "c2c_date_start",
        "c2c_condition_rating",
        "c2c_condition_rating_ord",
        "c2c_weather",
        "c2c_conditions",
        "c2c_title",
        "c2c_activities",
        "c2c_distance_km",
        "c2c_date_delta_days",
    ]
    for c in cols:
        out[c] = pd.NA if c not in ("c2c_condition_rating_ord", "c2c_distance_km", "c2c_date_delta_days") else np.nan

    if not Path(c2c_path).exists():
        return out
    c2c = read_table(c2c_path)
    c2c = c2c.dropna(subset=["lon", "lat", "date_start"]).copy()
    c2c["date_start"] = pd.to_datetime(c2c["date_start"], errors="coerce").dt.normalize()
    c2c = c2c.dropna(subset=["date_start"])
    if "has_condition_rating" in c2c.columns:
        preferred = c2c[c2c["has_condition_rating"].fillna(False)]
        if len(preferred):
            c2c = preferred
    if len(c2c) == 0:
        return out

    c2c_lat = c2c["lat"].to_numpy(dtype=float)
    c2c_lon = c2c["lon"].to_numpy(dtype=float)
    c2c_dates = c2c["date_start"].to_numpy()

    for idx, row in out.iterrows():
        if pd.isna(row.get("capture_date")) or pd.isna(row.get("lat")):
            continue
        dist = _haversine_km(float(row["lat"]), float(row["lon"]), c2c_lat, c2c_lon)
        day_delta = np.abs((c2c_dates - np.datetime64(row["capture_date"])) / np.timedelta64(1, "D")).astype(float)
        mask = (dist <= C2C_NEAR_KM) & (day_delta <= C2C_NEAR_DAYS)
        if not mask.any():
            continue
        score = dist + 0.5 * day_delta
        score = np.where(mask, score, np.inf)
        j = int(np.argmin(score))
        hit = c2c.iloc[j]
        out.at[idx, "c2c_document_id"] = int(hit["document_id"])
        out.at[idx, "c2c_date_start"] = hit["date_start"]
        out.at[idx, "c2c_condition_rating"] = hit.get("condition_rating")
        out.at[idx, "c2c_condition_rating_ord"] = hit.get("condition_rating_ord")
        out.at[idx, "c2c_weather"] = hit.get("weather")
        out.at[idx, "c2c_conditions"] = hit.get("conditions")
        out.at[idx, "c2c_title"] = hit.get("title")
        out.at[idx, "c2c_activities"] = hit.get("activities")
        out.at[idx, "c2c_distance_km"] = float(dist[j])
        out.at[idx, "c2c_date_delta_days"] = float(day_delta[j])
    return out


def _join_open_meteo(gt: pd.DataFrame, weather_path: Path) -> pd.DataFrame:
    out = gt.copy()
    if not Path(weather_path).exists():
        return out
    weather = read_table(weather_path)
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    cells = [_cell(r.lat, r.lon, precision=WX_CELL_PRECISION) for r in out.itertuples()]
    out["lat_cell"] = [c[0] for c in cells]
    out["lon_cell"] = [c[1] for c in cells]
    merged = out.merge(
        weather.rename(columns={"date": "capture_date"}),
        on=["capture_date", "lat_cell", "lon_cell"],
        how="left",
        suffixes=("", "_wx"),
    )
    rename = {
        "temperature_2m_mean": "wx_temp_c",
        "precipitation_sum": "wx_precip_mm",
        "rain_sum": "wx_rain_mm",
        "snowfall_sum": "wx_snowfall_cm",
        "weathercode": "wx_weathercode",
    }
    for src, dst in rename.items():
        if src in merged.columns:
            merged = merged.rename(columns={src: dst})
    return merged.drop(columns=["lat_cell", "lon_cell"], errors="ignore")


def join_conditions(
    gt_path=None,
    c2c_path=None,
    danger_path=None,
    force=False,
):
    ensure_dirs()
    gt_path = Path(gt_path or (PROCESSED / "matched_ground_truth_qc_pass.parquet"))
    if not gt_path.exists():
        alt = PROCESSED / "matched_ground_truth_qc_pass.csv"
        if alt.exists():
            gt_path = alt
        else:
            raise FileNotFoundError(f"missing matched ground truth: {gt_path}")
    if c2c_path is None:
        if (PROCESSED / "camptocamp_outings.parquet").exists():
            c2c_path = PROCESSED / "camptocamp_outings.parquet"
        else:
            c2c_path = PROCESSED / "camptocamp_outings_valais.parquet"
    c2c_path = Path(c2c_path)
    danger_path = Path(danger_path or (PROCESSED / "slf_danger_levels.parquet"))
    regions_path = PROCESSED / "slf_warnregions.gpkg"
    out_parquet = PROCESSED / "matched_ground_truth_conditions.parquet"
    out_csv = PROCESSED / "matched_ground_truth_conditions.csv"
    if out_parquet.exists() and not force:
        return out_parquet

    gt = read_table(gt_path)
    gt = _attach_capture_times(gt)
    gt = _assign_sectors(gt, regions_path)
    gt = _join_slf_danger(gt, danger_path)
    gt = _join_camptocamp(gt, c2c_path)

    wx_input = gt[["lat", "lon", "capture_date"]].rename(columns={"capture_date": "date"})
    weather_path = fetch_daily_weather(wx_input, force=False, precision=WX_CELL_PRECISION)
    gt = _join_open_meteo(gt, weather_path)

    gt["risk_label_source"] = np.where(
        gt["slf_danger_level"].notna(),
        "slf_danger",
        np.where(gt["c2c_condition_rating"].notna(), "camptocamp_condition", "terrain_only"),
    )
    gt["weather_varying_risk"] = np.where(
        gt["slf_danger_level"].notna(),
        gt["slf_danger_level"],
        gt["c2c_condition_rating_ord"],
    )

    write_table(gt, out_parquet)
    gt.to_csv(out_csv, index=False)
    report = {
        "out": str(out_parquet),
        "n_photos": len(gt),
        "n_with_capture_date": int(gt["capture_date"].notna().sum()),
        "n_with_slf_sector": int(gt["slf_sector_id"].notna().sum()),
        "n_with_slf_danger": int(gt["slf_danger_level"].notna().sum()),
        "n_with_c2c_match": int(gt["c2c_document_id"].notna().sum()),
        "n_with_c2c_rating": int(gt["c2c_condition_rating"].notna().sum()),
        "n_with_c2c_weather_text": int(gt["c2c_weather"].fillna("").astype(str).str.len().gt(0).sum()),
        "n_with_open_meteo": int(gt["wx_temp_c"].notna().sum()) if "wx_temp_c" in gt.columns else 0,
    }
    write_manifest("matched_ground_truth_conditions", **report)
    print("Condition join complete")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return out_parquet
