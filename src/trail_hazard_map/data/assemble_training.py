from pathlib import Path

import numpy as np
import pandas as pd

from trail_hazard_map.data.config_swiss import PROCESSED
from trail_hazard_map.data.ingest_open_meteo import _cell, fetch_daily_weather
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def _c2c_rows(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    has_photo = df["has_c2c_photo"].fillna(False) if "has_c2c_photo" in df.columns else False
    return pd.DataFrame(
        {
            "sample_id": "c2c_" + df["document_id"].astype(str),
            "source": "camptocamp",
            "sample_type": "outing_report",
            "date": pd.to_datetime(df.get("date_start"), errors="coerce"),
            "lat": df.get("lat"),
            "lon": df.get("lon"),
            "country": df.get("country"),
            "title": df.get("title"),
            "terrain_class": df.get("hiking_rating"),
            "condition_rating": df.get("condition_rating"),
            "condition_rating_ord": df.get("condition_rating_ord"),
            "weather_text": df.get("weather"),
            "conditions_text": df.get("conditions"),
            "slf_danger_level": df.get("slf_danger_level") if "slf_danger_level" in df.columns else np.nan,
            "wx_temp_c": df.get("wx_temp_c") if "wx_temp_c" in df.columns else np.nan,
            "wx_precip_mm": df.get("wx_precip_mm") if "wx_precip_mm" in df.columns else np.nan,
            "wx_snowfall_cm": df.get("wx_snowfall_cm") if "wx_snowfall_cm" in df.columns else np.nan,
            "photo_id": pd.NA,
            "photo_path": pd.NA,
            "has_gps": df["lat"].notna() & df["lon"].notna(),
            "has_photo": has_photo,
            "has_weather_obs": df["wx_temp_c"].notna() if "wx_temp_c" in df.columns else False,
            "has_condition_label": df["condition_rating"].notna()
            | (df["slf_danger_level"].notna() if "slf_danger_level" in df.columns else False),
        }
    )


def _c2c_outing_photo_rows(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    if "downloaded" in df.columns:
        df = df[df["downloaded"].fillna(False)]
    return pd.DataFrame(
        {
            "sample_id": "c2c_photo_" + df["photo_id"].astype(str),
            "source": "camptocamp_photo",
            "sample_type": "outing_photo",
            "date": pd.to_datetime(df.get("captured_at"), errors="coerce").fillna(
                pd.to_datetime(df.get("outing_date"), errors="coerce")
            ),
            "lat": df.get("lat"),
            "lon": df.get("lon"),
            "country": df.get("country"),
            "title": df.get("title"),
            "terrain_class": pd.NA,
            "condition_rating": df.get("condition_rating"),
            "condition_rating_ord": df.get("condition_rating_ord"),
            "weather_text": df.get("weather_text"),
            "conditions_text": df.get("conditions_text"),
            "slf_danger_level": np.nan,
            "wx_temp_c": df.get("wx_temp_c") if "wx_temp_c" in df.columns else np.nan,
            "wx_precip_mm": df.get("wx_precip_mm") if "wx_precip_mm" in df.columns else np.nan,
            "wx_snowfall_cm": df.get("wx_snowfall_cm") if "wx_snowfall_cm" in df.columns else np.nan,
            "photo_id": df.get("photo_id"),
            "photo_path": df.get("photo_path"),
            "has_gps": df["lat"].notna() & df["lon"].notna(),
            "has_photo": True,
            "has_weather_obs": df["wx_temp_c"].notna() if "wx_temp_c" in df.columns else False,
            "has_condition_label": df.get("condition_rating").notna()
            if "condition_rating" in df.columns
            else False,
        }
    )


def _mapillary_near_rows(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    return pd.DataFrame(
        {
            "sample_id": "mly_near_" + df["photo_id"].astype(str),
            "source": "mapillary_near_outing",
            "sample_type": "trail_photo",
            "date": pd.to_datetime(df.get("captured_at"), errors="coerce"),
            "lat": df.get("lat"),
            "lon": df.get("lon"),
            "country": df.get("country"),
            "title": pd.NA,
            "terrain_class": pd.NA,
            "condition_rating": df.get("condition_rating"),
            "condition_rating_ord": df.get("condition_rating_ord"),
            "weather_text": df.get("weather_text") if "weather_text" in df.columns else pd.NA,
            "conditions_text": df.get("conditions_text") if "conditions_text" in df.columns else pd.NA,
            "slf_danger_level": np.nan,
            "wx_temp_c": df.get("wx_temp_c") if "wx_temp_c" in df.columns else np.nan,
            "wx_precip_mm": df.get("wx_precip_mm") if "wx_precip_mm" in df.columns else np.nan,
            "wx_snowfall_cm": df.get("wx_snowfall_cm") if "wx_snowfall_cm" in df.columns else np.nan,
            "photo_id": df.get("photo_id"),
            "photo_path": pd.NA,
            "has_gps": df["lat"].notna() & df["lon"].notna(),
            "has_photo": True,
            "has_weather_obs": df["wx_temp_c"].notna() if "wx_temp_c" in df.columns else False,
            "has_condition_label": df.get("condition_rating").notna()
            if "condition_rating" in df.columns
            else False,
        }
    )


def _photo_rows(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    return pd.DataFrame(
        {
            "sample_id": "photo_" + df["photo_id"].astype(str),
            "source": "mapillary+swiss+conditions",
            "sample_type": "trail_photo",
            "date": pd.to_datetime(df.get("capture_date"), errors="coerce"),
            "lat": df.get("lat"),
            "lon": df.get("lon"),
            "country": "Switzerland",
            "title": df.get("name"),
            "terrain_class": df.get("swiss_class"),
            "condition_rating": df.get("c2c_condition_rating"),
            "condition_rating_ord": df.get("c2c_condition_rating_ord"),
            "weather_text": df.get("c2c_weather"),
            "conditions_text": df.get("c2c_conditions"),
            "slf_danger_level": df.get("slf_danger_level") if "slf_danger_level" in df.columns else np.nan,
            "wx_temp_c": df.get("wx_temp_c") if "wx_temp_c" in df.columns else np.nan,
            "wx_precip_mm": df.get("wx_precip_mm") if "wx_precip_mm" in df.columns else np.nan,
            "wx_snowfall_cm": df.get("wx_snowfall_cm") if "wx_snowfall_cm" in df.columns else np.nan,
            "photo_id": df.get("photo_id"),
            "photo_path": df.get("photo_path"),
            "has_gps": df["lat"].notna() & df["lon"].notna(),
            "has_photo": True,
            "has_weather_obs": df["wx_temp_c"].notna() if "wx_temp_c" in df.columns else False,
            "has_condition_label": df["c2c_condition_rating"].notna()
            | (df["slf_danger_level"].notna() if "slf_danger_level" in df.columns else False),
        }
    )


def _netc_rows(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    wx_input = df.dropna(subset=["lat", "lon", "report_date"])[["lat", "lon", "report_date"]].rename(
        columns={"report_date": "date"}
    )
    if len(wx_input):
        fetch_daily_weather(wx_input, force=False)
        weather = read_table(PROCESSED / "open_meteo_daily.parquet")
        weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
        cells = [
            _cell(r.lat, r.lon) if pd.notna(r.lat) and pd.notna(r.lon) else (None, None)
            for r in df.itertuples()
        ]
        df = df.copy()
        df["lat_cell"] = [c[0] for c in cells]
        df["lon_cell"] = [c[1] for c in cells]
        df["outing_date"] = pd.to_datetime(df["report_date"], errors="coerce").dt.normalize()
        df = df.merge(
            weather.rename(columns={"date": "outing_date"}),
            on=["outing_date", "lat_cell", "lon_cell"],
            how="left",
        )
    return pd.DataFrame(
        {
            "sample_id": "netc_" + df["entry_id"].astype(str),
            "source": "newenglandtrailconditions",
            "sample_type": "trail_condition_report",
            "date": pd.to_datetime(df.get("report_date"), errors="coerce"),
            "lat": df.get("lat"),
            "lon": df.get("lon"),
            "country": "United States",
            "title": df.get("peaks_trails"),
            "terrain_class": pd.NA,
            "condition_rating": df.get("surface_conditions"),
            "condition_rating_ord": df.get("condition_rating_ord"),
            "weather_text": pd.NA,
            "conditions_text": df.get("surface_conditions"),
            "slf_danger_level": np.nan,
            "wx_temp_c": df.get("temperature_2m_mean") if "temperature_2m_mean" in df.columns else np.nan,
            "wx_precip_mm": df.get("precipitation_sum") if "precipitation_sum" in df.columns else np.nan,
            "wx_snowfall_cm": df.get("snowfall_sum") if "snowfall_sum" in df.columns else np.nan,
            "photo_id": pd.NA,
            "photo_path": pd.NA,
            "has_gps": df.get("has_gps", False),
            "has_photo": False,
            "has_weather_obs": df["temperature_2m_mean"].notna()
            if "temperature_2m_mean" in df.columns
            else False,
            "has_condition_label": df.get("condition_rating_ord").notna(),
        }
    )


def _us_photo_rows(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    if df.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "sample_id": "us_photo_" + df["photo_id"].astype(str),
            "source": "us_" + df["source"].astype(str),
            "sample_type": "trail_photo",
            "date": pd.to_datetime(df.get("capture_date"), errors="coerce"),
            "lat": df.get("lat"),
            "lon": df.get("lon"),
            "country": "United States",
            "title": df.get("name"),
            "terrain_class": df.get("terrain_class"),
            "condition_rating": pd.NA,
            "condition_rating_ord": np.nan,
            "weather_text": pd.NA,
            "conditions_text": pd.NA,
            "slf_danger_level": np.nan,
            "wx_temp_c": df.get("wx_temp_c") if "wx_temp_c" in df.columns else np.nan,
            "wx_precip_mm": df.get("wx_precip_mm") if "wx_precip_mm" in df.columns else np.nan,
            "wx_snowfall_cm": df.get("wx_snowfall_cm") if "wx_snowfall_cm" in df.columns else np.nan,
            "photo_id": df.get("photo_id"),
            "photo_path": df.get("photo_path"),
            "has_gps": df["lat"].notna() & df["lon"].notna(),
            "has_photo": df.get("downloaded").fillna(True) if "downloaded" in df.columns else True,
            "has_weather_obs": df["wx_temp_c"].notna() if "wx_temp_c" in df.columns else False,
            "has_condition_label": False,
        }
    )


def _us_condition_rows(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    if df.empty:
        return pd.DataFrame()
    # NETC is already ingested by _netc_rows; add non-NETC US condition sources here.
    df = df[df["source"] != "newenglandtrailconditions"].copy()
    if df.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "sample_id": df["cond_id"].astype(str),
            "source": df["source"].astype(str),
            "sample_type": "trail_condition_report",
            "date": pd.to_datetime(df.get("date"), errors="coerce"),
            "lat": df.get("lat"),
            "lon": df.get("lon"),
            "country": "United States",
            "title": df.get("title"),
            "terrain_class": pd.NA,
            "condition_rating": df.get("condition_rating"),
            "condition_rating_ord": df.get("condition_rating_ord"),
            "weather_text": df.get("weather_text"),
            "conditions_text": df.get("conditions_text"),
            "slf_danger_level": df.get("avy_danger_level") if "avy_danger_level" in df.columns else np.nan,
            "wx_temp_c": df.get("wx_temp_c") if "wx_temp_c" in df.columns else np.nan,
            "wx_precip_mm": df.get("wx_precip_mm") if "wx_precip_mm" in df.columns else np.nan,
            "wx_snowfall_cm": df.get("wx_snowfall_cm") if "wx_snowfall_cm" in df.columns else np.nan,
            "photo_id": pd.NA,
            "photo_path": pd.NA,
            "has_gps": df["lat"].notna() & df["lon"].notna(),
            "has_photo": False,
            "has_weather_obs": df["wx_temp_c"].notna() if "wx_temp_c" in df.columns else False,
            "has_condition_label": df["condition_rating_ord"].notna()
            | (df["avy_danger_level"].notna() if "avy_danger_level" in df.columns else False),
        }
    )


def assemble_training_samples(force=False):
    ensure_dirs()
    out_parquet = PROCESSED / "training_samples.parquet"
    if out_parquet.exists() and not force:
        return {"out": str(out_parquet), "n_samples": len(read_table(out_parquet))}

    c2c_path = PROCESSED / "camptocamp_outings_conditions.parquet"
    if not c2c_path.exists():
        c2c_path = PROCESSED / "camptocamp_outings.parquet"
    photo_path = PROCESSED / "matched_ground_truth_conditions.parquet"
    c2c_photo_path = PROCESSED / "camptocamp_outing_photos.parquet"
    mly_near_path = PROCESSED / "mapillary_near_outings.parquet"
    netc_path = PROCESSED / "netc_reports.parquet"
    us_photo_path = PROCESSED / "us_matched_ground_truth_qc_pass.parquet"
    us_cond_path = PROCESSED / "us_conditions.parquet"

    parts = [
        _c2c_rows(c2c_path),
        _photo_rows(photo_path),
        _c2c_outing_photo_rows(c2c_photo_path),
        _mapillary_near_rows(mly_near_path),
        _netc_rows(netc_path),
        _us_photo_rows(us_photo_path),
        _us_condition_rows(us_cond_path),
    ]
    parts = [p for p in parts if len(p)]
    if not parts:
        raise FileNotFoundError("no source tables found to assemble training samples")
    train = pd.concat(parts, ignore_index=True)
    train["date"] = pd.to_datetime(train["date"], errors="coerce")
    train["completeness"] = (
        train["has_gps"].astype(int)
        + train["has_condition_label"].astype(int)
        + train["has_weather_obs"].astype(int)
        + train["has_photo"].astype(int)
    )
    write_table(train, out_parquet)
    train.to_csv(PROCESSED / "training_samples.csv", index=False)
    report = {
        "out": str(out_parquet),
        "n_samples": len(train),
        "n_camptocamp": int((train["source"] == "camptocamp").sum()),
        "n_camptocamp_photos": int((train["source"] == "camptocamp_photo").sum()),
        "n_mapillary_near": int((train["source"] == "mapillary_near_outing").sum()),
        "n_photos": int(train["sample_type"].isin(["trail_photo", "outing_photo"]).sum()),
        "n_netc": int((train["source"] == "newenglandtrailconditions").sum()),
        "n_with_gps": int(train["has_gps"].sum()),
        "n_with_condition_label": int(train["has_condition_label"].sum()),
        "n_with_weather_obs": int(train["has_weather_obs"].sum()),
        "n_with_photo": int(train["has_photo"].sum()),
        "n_full_stack_gps_condition_weather": int(
            (train["has_gps"] & train["has_condition_label"] & train["has_weather_obs"]).sum()
        ),
        "n_full_stack_plus_photo": int(
            (
                train["has_gps"]
                & train["has_condition_label"]
                & train["has_weather_obs"]
                & train["has_photo"]
            ).sum()
        ),
    }
    write_manifest("training_samples", **report)
    print("Unified training dataset complete")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report
