"""Attach captured_at + weather to photo tables (outing copy, then Open-Meteo backfill)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trail_hazard_map.data.config_swiss import PROCESSED
from trail_hazard_map.data.ingest_open_meteo import _cell, fetch_daily_weather
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

WX_COLS = ("wx_temp_c", "wx_precip_mm", "wx_rain_mm", "wx_snowfall_cm", "wx_weathercode")
OUTING_WX_RENAME = {
    "wx_temp_c": "wx_temp_c",
    "wx_precip_mm": "wx_precip_mm",
    "wx_rain_mm": "wx_rain_mm",
    "wx_snowfall_cm": "wx_snowfall_cm",
    "wx_weathercode": "wx_weathercode",
    "weather": "weather_text",
    "conditions": "conditions_text",
    "condition_rating": "condition_rating",
    "condition_rating_ord": "condition_rating_ord",
    "date_start": "outing_date",
}


def _ensure_captured_at(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "captured_at" not in out.columns:
        out["captured_at"] = pd.NaT
    out["captured_at"] = pd.to_datetime(out["captured_at"], utc=True, errors="coerce")

    # Fallbacks for C2C outing photos.
    for col in ("date_time", "outing_date", "c2c_date_start", "capture_date"):
        if col not in out.columns:
            continue
        fill = pd.to_datetime(out[col], utc=True, errors="coerce")
        out["captured_at"] = out["captured_at"].fillna(fill)

    if "captured_at_ms" in out.columns:
        ms = pd.to_numeric(out["captured_at_ms"], errors="coerce")
        from_ms = pd.to_datetime(ms, unit="ms", utc=True, errors="coerce")
        out["captured_at"] = out["captured_at"].fillna(from_ms)

    out["capture_date"] = out["captured_at"].dt.tz_localize(None).dt.normalize()
    # If still missing, try non-tz outing_date normalize.
    if "outing_date" in out.columns:
        od = pd.to_datetime(out["outing_date"], errors="coerce")
        if getattr(od.dt, "tz", None) is not None:
            od = od.dt.tz_localize(None)
        out["capture_date"] = out["capture_date"].fillna(od.dt.normalize())
    return out


def _copy_outing_weather(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in WX_COLS:
        if c not in out.columns:
            out[c] = np.nan

    outings_path = PROCESSED / "camptocamp_outings_conditions.parquet"
    if not outings_path.exists():
        outings_path = PROCESSED / "camptocamp_outings.parquet"
    if not outings_path.exists() or "outing_id" not in out.columns:
        return out

    outings = read_table(outings_path)
    keep = ["document_id"]
    for src in OUTING_WX_RENAME:
        if src in outings.columns:
            keep.append(src)
    outings = outings[keep].drop_duplicates(subset=["document_id"])
    outings = outings.rename(columns={"document_id": "outing_id", **{k: v for k, v in OUTING_WX_RENAME.items() if k in outings.columns and k != "document_id"}})

    # Avoid suffix collisions: only pull columns we need to fill.
    pull = ["outing_id"] + [c for c in outings.columns if c != "outing_id"]
    outings = outings[pull]

    merged = out.merge(outings, on="outing_id", how="left", suffixes=("", "_outing"))
    # Prefer existing non-null photo values; fill from outing.
    for col in list(WX_COLS) + ["weather_text", "conditions_text", "condition_rating", "condition_rating_ord", "outing_date"]:
        src = f"{col}_outing"
        if col in merged.columns and src in merged.columns:
            merged[col] = merged[col].where(merged[col].notna(), merged[src])
            merged = merged.drop(columns=[src])
        elif src in merged.columns:
            merged = merged.rename(columns={src: col})
    # Mirror into Mattertal-style c2c_* names when empty.
    if "condition_rating" in merged.columns:
        if "c2c_condition_rating" not in merged.columns:
            merged["c2c_condition_rating"] = merged["condition_rating"]
        else:
            merged["c2c_condition_rating"] = merged["c2c_condition_rating"].where(
                merged["c2c_condition_rating"].notna(), merged["condition_rating"]
            )
    if "condition_rating_ord" in merged.columns:
        if "c2c_condition_rating_ord" not in merged.columns:
            merged["c2c_condition_rating_ord"] = merged["condition_rating_ord"]
        else:
            merged["c2c_condition_rating_ord"] = merged["c2c_condition_rating_ord"].where(
                merged["c2c_condition_rating_ord"].notna(), merged["condition_rating_ord"]
            )
    if "weather_text" in merged.columns:
        if "c2c_weather" not in merged.columns:
            merged["c2c_weather"] = merged["weather_text"]
        else:
            merged["c2c_weather"] = merged["c2c_weather"].where(merged["c2c_weather"].notna(), merged["weather_text"])
    if "conditions_text" in merged.columns:
        if "c2c_conditions" not in merged.columns:
            merged["c2c_conditions"] = merged["conditions_text"]
        else:
            merged["c2c_conditions"] = merged["c2c_conditions"].where(
                merged["c2c_conditions"].notna(), merged["conditions_text"]
            )
    if "outing_id" in merged.columns:
        if "c2c_document_id" not in merged.columns:
            merged["c2c_document_id"] = merged["outing_id"]
        else:
            merged["c2c_document_id"] = merged["c2c_document_id"].where(
                merged["c2c_document_id"].notna(), merged["outing_id"]
            )
    return merged


def _backfill_open_meteo(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in WX_COLS:
        if c not in out.columns:
            out[c] = np.nan
    need = out["wx_temp_c"].isna() & out["lat"].notna() & out["lon"].notna() & out["capture_date"].notna()
    if not need.any():
        return out

    wx_input = out.loc[need, ["lat", "lon", "capture_date"]].rename(columns={"capture_date": "date"})
    print(f"Open-Meteo backfill for {int(need.sum())} photos missing wx")
    weather_path = fetch_daily_weather(wx_input, force=False, precision=0.25)
    weather = read_table(weather_path)
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()

    cells = [_cell(r.lat, r.lon) for r in out.itertuples()]
    out["lat_cell"] = [c[0] for c in cells]
    out["lon_cell"] = [c[1] for c in cells]
    merged = out.merge(
        weather.rename(columns={"date": "capture_date"}),
        on=["capture_date", "lat_cell", "lon_cell"],
        how="left",
        suffixes=("", "_om"),
    )
    rename = {
        "temperature_2m_mean": "wx_temp_c",
        "precipitation_sum": "wx_precip_mm",
        "rain_sum": "wx_rain_mm",
        "snowfall_sum": "wx_snowfall_cm",
        "weathercode": "wx_weathercode",
    }
    for src, dst in rename.items():
        om = f"{src}"
        if om in merged.columns:
            if dst not in merged.columns:
                merged[dst] = merged[om]
            else:
                merged[dst] = merged[dst].where(merged[dst].notna(), merged[om])
            if om != dst:
                merged = merged.drop(columns=[om], errors="ignore")
        # also handle _om suffix if merge collided
        om2 = f"{src}_om"
        if om2 in merged.columns:
            merged[dst] = merged[dst].where(merged[dst].notna(), merged[om2])
            merged = merged.drop(columns=[om2], errors="ignore")
    return merged.drop(columns=["lat_cell", "lon_cell"], errors="ignore")


def enrich_photo_weather(force=True, assemble=False):
    ensure_dirs()
    # 1) Enrich C2C outing photo catalog
    c2c_path = PROCESSED / "camptocamp_outing_photos.parquet"
    if c2c_path.exists():
        c2c = read_table(c2c_path)
        c2c = _ensure_captured_at(c2c)
        c2c = _copy_outing_weather(c2c)
        c2c = _backfill_open_meteo(c2c)
        write_table(c2c, c2c_path)
        c2c.to_csv(PROCESSED / "camptocamp_outing_photos.csv", index=False)
        print(
            f"C2C photos: {len(c2c)} captured_at={int(c2c['captured_at'].notna().sum())} "
            f"wx={int(c2c['wx_temp_c'].notna().sum())}"
        )

    # 2) Enrich Mapillary-near catalog (used by training assemble)
    mly_path = PROCESSED / "mapillary_near_outings.parquet"
    if mly_path.exists():
        mly = read_table(mly_path)
        mly = _ensure_captured_at(mly)
        mly = _copy_outing_weather(mly)
        mly = _backfill_open_meteo(mly)
        write_table(mly, mly_path)
        mly.to_csv(PROCESSED / "mapillary_near_outings.csv", index=False)
        print(
            f"Mapillary-near: {len(mly)} captured_at={int(mly['captured_at'].notna().sum())} "
            f"wx={int(mly['wx_temp_c'].notna().sum())}"
        )

    # 3) Enrich matched photo–segment table
    match_path = PROCESSED / "photos_matched_segments.parquet"
    if not match_path.exists():
        raise FileNotFoundError("missing photos_matched_segments.parquet; run match-photos-segments first")
    photos = read_table(match_path)
    photos = _ensure_captured_at(photos)
    photos = _copy_outing_weather(photos)
    photos = _backfill_open_meteo(photos)
    write_table(photos, match_path)
    photos.to_csv(PROCESSED / "photos_matched_segments.csv", index=False)

    matched = photos["matched"].fillna(False) if "matched" in photos.columns else pd.Series(True, index=photos.index)
    report = {
        "out": str(match_path),
        "n_photos": len(photos),
        "n_with_captured_at": int(photos["captured_at"].notna().sum()),
        "n_with_capture_date": int(photos["capture_date"].notna().sum()),
        "n_with_wx_temp": int(photos["wx_temp_c"].notna().sum()),
        "n_matched": int(matched.sum()),
        "n_matched_with_captured_at": int((matched & photos["captured_at"].notna()).sum()),
        "n_matched_with_wx": int((matched & photos["wx_temp_c"].notna()).sum()),
    }
    write_manifest("photos_weather", **report)
    print("Photo weather enrich complete")
    for k, v in report.items():
        print(f"  {k}: {v}")

    if assemble:
        from trail_hazard_map.data.assemble_training import assemble_training_samples

        assemble_training_samples(force=True)
    return match_path
