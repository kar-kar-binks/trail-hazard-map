"""Ingest U.S. dated trail condition & winter danger sources.

Combines:
1. Cleaned New England Trail Conditions (NETC) reports already in processed/
2. Avalanche.org public forecast map-layer (US danger 1-5 zones, SLF analogue)
3. CAIC public field observation reports (Colorado backcountry obs + photo URLs)
4. Optional NPS Alerts API (skipped gracefully when NPS_API_KEY is unset)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from shapely.geometry import shape

from trail_hazard_map.data.config_us import (
    AVALANCHE_ORG_MAP_LAYER_URL,
    CAIC_FIELD_REPORTS_URL,
    NPS_ALERTS_URL,
    PROCESSED,
    US_AOIS,
    US_RAW,
)
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research (US conditions ingest)"


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return s


def _clean_netc() -> pd.DataFrame:
    path = PROCESSED / "netc_reports.parquet"
    if not path.exists():
        path = PROCESSED / "netc_reports.csv"
    if not path.exists():
        return pd.DataFrame()
    df = read_table(path).copy()
    bad_surface = df["surface_conditions"].astype(str).str.contains(
        "Submit Trail Conditions Report", case=False, na=False
    )
    df = df[~bad_surface].copy()
    df["report_date"] = pd.to_datetime(df.get("report_date"), errors="coerce")
    has_label = df.get("condition_rating_ord").notna() | (
        df.get("surface_conditions").fillna("").astype(str).str.strip() != ""
    )
    df = df[df["report_date"].notna() & has_label].copy()
    if df.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "cond_id": "netc_" + df["entry_id"].astype(str),
            "source": "newenglandtrailconditions",
            "date": df["report_date"],
            "lat": pd.to_numeric(df.get("lat"), errors="coerce"),
            "lon": pd.to_numeric(df.get("lon"), errors="coerce"),
            "title": df.get("peaks_trails"),
            "condition_rating": df.get("surface_conditions"),
            "condition_rating_ord": pd.to_numeric(df.get("condition_rating_ord"), errors="coerce"),
            "avy_danger_level": np.nan,
            "weather_text": pd.NA,
            "conditions_text": df.get("surface_conditions"),
            "photo_url": pd.NA,
        }
    )


def _ingest_avalanche_org(force=False) -> pd.DataFrame:
    out_json = US_RAW / "avalanche" / "map_layer.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if not out_json.exists() or force:
        try:
            r = _session().get(AVALANCHE_ORG_MAP_LAYER_URL, timeout=60)
            r.raise_for_status()
            out_json.write_text(r.text)
        except Exception as exc:
            print(f"[US conditions] Avalanche.org skipped ({exc})", flush=True)
            return pd.DataFrame()

    try:
        body = json.loads(out_json.read_text())
    except Exception:
        return pd.DataFrame()

    rows = []
    for feat in body.get("features") or []:
        props = feat.get("properties") or {}
        geom_d = feat.get("geometry")
        lat = lon = np.nan
        if geom_d:
            try:
                c = shape(geom_d).centroid
                lon, lat = float(c.x), float(c.y)
            except Exception:
                pass
        danger = props.get("danger_level")
        try:
            danger = float(danger) if danger is not None and float(danger) >= 1 else np.nan
        except (TypeError, ValueError):
            danger = np.nan
        dt = pd.to_datetime(props.get("start_date") or props.get("published_time"), errors="coerce", utc=True)
        rows.append(
            {
                "cond_id": f"avy_{feat.get('id') or props.get('zone_id')}_{str(dt)[:10]}",
                "source": "avalanche_org",
                "date": dt.tz_localize(None) if pd.notna(dt) and getattr(dt, "tzinfo", None) else dt,
                "lat": lat,
                "lon": lon,
                "title": f"{props.get('center', '')} - {props.get('name', '')}".strip(" -"),
                "condition_rating": props.get("danger"),
                "condition_rating_ord": danger - 1.0 if pd.notna(danger) else np.nan,
                "avy_danger_level": danger,
                "weather_text": pd.NA,
                "conditions_text": props.get("travel_advice"),
                "photo_url": pd.NA,
            }
        )
    return pd.DataFrame(rows)


def _ingest_caic_reports(max_pages=40, per_page=100, force=False) -> pd.DataFrame:
    out_json = US_RAW / "caic" / "observation_reports.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if not out_json.exists() or force:
        session = _session()
        records = []
        for page in range(1, max_pages + 1):
            try:
                r = session.get(
                    CAIC_FIELD_REPORTS_URL,
                    params={"page": page, "per": per_page},
                    timeout=60,
                )
                if r.status_code in (403, 404, 429):
                    print(f"[US conditions] CAIC stopped at page {page} (HTTP {r.status_code})", flush=True)
                    break
                r.raise_for_status()
                data = r.json()
                batch = data if isinstance(data, list) else (data.get("data") or data.get("results") or [])
                if not batch:
                    break
                records.extend(batch)
                if len(batch) < per_page:
                    break
                time.sleep(0.35)
            except Exception as exc:
                print(f"[US conditions] CAIC stopped at page {page} ({exc})", flush=True)
                break
        out_json.write_text(json.dumps(records))
    else:
        try:
            records = json.loads(out_json.read_text())
        except Exception:
            records = []

    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rid = rec.get("id") or rec.get("report_id")
        lat = pd.to_numeric(rec.get("latitude") or rec.get("lat"), errors="coerce")
        lon = pd.to_numeric(rec.get("longitude") or rec.get("lon"), errors="coerce")
        dt = pd.to_datetime(rec.get("observed_at") or rec.get("created_at"), errors="coerce", utc=True)
        if pd.notna(dt) and getattr(dt, "tzinfo", None):
            dt = dt.tz_localize(None)
        weather_txt = rec.get("weather_summary") or rec.get("weather")
        cond_txt = rec.get("snowpack_summary") or rec.get("observation_summary") or rec.get("comments") or rec.get("description")
        media = rec.get("media") or rec.get("photos") or []
        photo_url = None
        if isinstance(media, list) and media:
            first = media[0]
            if isinstance(first, dict):
                photo_url = first.get("url") or first.get("full_url") or first.get("large_url")
            elif isinstance(first, str):
                photo_url = first
        rows.append(
            {
                "cond_id": f"caic_{rid}",
                "source": "caic_field_report",
                "date": dt,
                "lat": lat,
                "lon": lon,
                "title": rec.get("title") or rec.get("area") or "CAIC Field Report",
                "condition_rating": rec.get("avalanche_activity") or rec.get("cracking") or "field_observation",
                "condition_rating_ord": np.nan,
                "avy_danger_level": np.nan,
                "weather_text": str(weather_txt) if weather_txt else pd.NA,
                "conditions_text": str(cond_txt) if cond_txt else pd.NA,
                "photo_url": photo_url if photo_url else pd.NA,
            }
        )
    return pd.DataFrame(rows)


def _ingest_nps_alerts(force=False) -> pd.DataFrame:
    api_key = os.environ.get("NPS_API_KEY", "").strip()
    if not api_key:
        print("[US conditions] NPS Alerts skipped (NPS_API_KEY not set)", flush=True)
        return pd.DataFrame()
    out_json = US_RAW / "nps" / "alerts.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    park_codes = sorted({c for a in US_AOIS for c in a.get("nps_codes", ())})
    if not park_codes:
        return pd.DataFrame()
    if not out_json.exists() or force:
        try:
            r = _session().get(
                NPS_ALERTS_URL,
                params={"parkCode": ",".join(park_codes), "limit": 500},
                headers={"X-Api-Key": api_key},
                timeout=60,
            )
            r.raise_for_status()
            out_json.write_text(r.text)
        except Exception as exc:
            print(f"[US conditions] NPS Alerts failed ({exc})", flush=True)
            return pd.DataFrame()

    cat_ord = {"Information": 0, "Caution": 2, "Park Closure": 4, "Danger": 4}
    body = json.loads(out_json.read_text())
    rows = []
    for item in body.get("data") or []:
        cat = item.get("category")
        dt = pd.to_datetime(item.get("lastIndexedDate"), errors="coerce")
        rows.append(
            {
                "cond_id": f"nps_alert_{item.get('id')}",
                "source": "nps_alerts",
                "date": dt,
                "lat": np.nan,
                "lon": np.nan,
                "title": f"{item.get('parkCode', '').upper()}: {item.get('title', '')}".strip(": "),
                "condition_rating": cat,
                "condition_rating_ord": cat_ord.get(cat, np.nan),
                "avy_danger_level": np.nan,
                "weather_text": pd.NA,
                "conditions_text": item.get("description"),
                "photo_url": pd.NA,
            }
        )
    return pd.DataFrame(rows)


def ingest_us_conditions(force=False, caic_pages=40):
    ensure_dirs()
    out_parquet = PROCESSED / "us_conditions.parquet"
    out_csv = PROCESSED / "us_conditions.csv"

    parts = [
        _clean_netc(),
        _ingest_avalanche_org(force=force),
        _ingest_caic_reports(max_pages=caic_pages, force=force),
        _ingest_nps_alerts(force=force),
    ]
    parts = [p for p in parts if len(p)]
    if parts:
        df = pd.concat(parts, ignore_index=True)
    else:
        df = pd.DataFrame(
            columns=[
                "cond_id",
                "source",
                "date",
                "lat",
                "lon",
                "title",
                "condition_rating",
                "condition_rating_ord",
                "avy_danger_level",
                "weather_text",
                "conditions_text",
                "photo_url",
            ]
        )

    write_table(df, out_parquet)
    df.to_csv(out_csv, index=False)

    by_src = df["source"].value_counts().to_dict() if len(df) else {}
    summary = {
        "n_conditions": len(df),
        "by_source": json.dumps(by_src),
        "n_with_gps": int((df["lat"].notna() & df["lon"].notna()).sum()) if len(df) else 0,
        "out_parquet": str(out_parquet),
    }
    write_manifest("us_conditions", **summary)
    print(f"[US conditions] total={len(df)} {by_src}", flush=True)
    return summary
