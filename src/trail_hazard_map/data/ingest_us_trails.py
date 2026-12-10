"""Ingest Continental U.S. trail geometry & raw class labels (USFS + NPS + OSM).

Produces 50 m trail segments across all US_AOIS in EPSG:5070, preserving raw
USFS trail_class, NPS TRLCLASS, and OSM sac_scale alongside a provenance column
(`terrain_class_source`) so cross-region label standardization can be refined
downstream without re-downloading.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString, MultiLineString, shape
from shapely.ops import substring

from trail_hazard_map.data.config_us import (
    BEARING_TOL_DEG,
    CRS_US_METRIC,
    CRS_WGS84,
    JOIN_BUFFER_M,
    NPS_TRAILS_URL,
    OSM_HIGHWAYS,
    OVERPASS_MIRRORS,
    PROCESSED,
    SAC_TO_ORDINAL,
    SEGMENT_MAX_M,
    USFS_CLASS_TO_ORDINAL,
    USFS_TRAILS_URL,
    US_AOIS,
    US_INTERIM,
    US_RAW,
)
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research (US trails ingest)"


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _angle_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _line_bearing(geom):
    if geom is None or geom.is_empty or geom.geom_type != "LineString" or len(geom.coords) < 2:
        return np.nan
    dx = geom.coords[-1][0] - geom.coords[0][0]
    dy = geom.coords[-1][1] - geom.coords[0][1]
    if dx == 0 and dy == 0:
        return np.nan
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def _parse_trail_class_digit(val):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    m = re.search(r"[1-5]", str(val))
    return m.group(0) if m else None


def _segmentize_line(geom, max_m=SEGMENT_MAX_M):
    if geom is None or geom.is_empty:
        return []
    lines = list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]
    out = []
    for line in lines:
        if line.geom_type != "LineString" or line.length < 1.0:
            continue
        L = line.length
        n = max(1, int(math.ceil(L / max_m)))
        step = L / n
        for k in range(n):
            seg = substring(line, k * step, min(L, (k + 1) * step))
            if seg.geom_type == "LineString" and seg.length >= 1.0:
                out.append(seg)
    return out


def _fetch_arcgis_bbox(url, out_geojson: Path, bbox, out_fields, page_size=1000, force=False):
    if out_geojson.exists() and out_geojson.stat().st_size > 20 and not force:
        return out_geojson
    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    west, south, east, north = bbox
    session = _session()
    features = []
    offset = 0
    while True:
        params = {
            "where": "1=1",
            "geometry": f"{west},{south},{east},{north}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": out_fields,
            "outSR": "4326",
            "returnGeometry": "true",
            "f": "geojson",
            "resultRecordCount": str(page_size),
            "resultOffset": str(offset),
        }
        r = None
        for attempt in range(4):
            try:
                r = session.get(url, params=params, timeout=180)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(4 * (attempt + 1))
                    continue
                r.raise_for_status()
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"ArcGIS query failed for {url}: {exc}") from exc
                time.sleep(4 * (attempt + 1))
        body = r.json()
        if "error" in body:
            raise RuntimeError(f"ArcGIS error: {body['error']}")
        batch = body.get("features") or []
        features.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
        time.sleep(0.25)

    out_geojson.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return out_geojson


def _fetch_osm_bbox(out_json: Path, bbox, force=False):
    if out_json.exists() and out_json.stat().st_size > 100 and not force:
        return out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    west, south, east, north = bbox
    hw = "|".join(OSM_HIGHWAYS)
    q = f"""
[out:json][timeout:180];
(
  way["highway"~"^({hw})$"]({south},{west},{north},{east});
);
out body geom;
"""
    session = _session()
    last_err = None
    for url in OVERPASS_MIRRORS:
        for attempt in range(3):
            try:
                r = session.post(url, data={"data": q}, timeout=240)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(8 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                out_json.write_text(json.dumps(data))
                return out_json
            except Exception as exc:
                last_err = exc
                time.sleep(6 * (attempt + 1))
    raise RuntimeError(f"Overpass failed for {out_json.name}: {last_err}")


def _load_geojson_lines(path: Path, source_tag: str) -> gpd.GeoDataFrame:
    if not path or not path.exists():
        return gpd.GeoDataFrame(columns=["name", "raw_class", "surface", "source_tag", "geometry"], crs=CRS_US_METRIC)
    data = json.loads(path.read_text())
    rows = []
    for feat in data.get("features") or []:
        geom_d = feat.get("geometry")
        if not geom_d:
            continue
        try:
            geom = shape(geom_d)
        except Exception:
            continue
        if geom.is_empty:
            continue
        props = feat.get("properties") or {}
        if source_tag == "usfs":
            name = props.get("trail_name") or props.get("TRAIL_NAME")
            raw_cls = props.get("trail_class") or props.get("TRAIL_CLASS")
            surf = props.get("trail_surface") or props.get("TRAIL_SURFACE")
        else:
            name = props.get("TRLNAME") or props.get("trlname")
            raw_cls = props.get("TRLCLASS") or props.get("trlclass")
            surf = props.get("TRLSURFACE") or props.get("trlsurface")
        rows.append(
            {
                "name": str(name).strip() if name else None,
                "raw_class": str(raw_cls).strip() if raw_cls is not None else None,
                "class_digit": _parse_trail_class_digit(raw_cls),
                "surface": str(surf).strip() if surf else None,
                "source_tag": source_tag,
                "geometry": geom,
            }
        )
    if not rows:
        return gpd.GeoDataFrame(
            columns=["name", "raw_class", "class_digit", "surface", "source_tag", "geometry"],
            crs=CRS_US_METRIC,
        )
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS_WGS84).to_crs(CRS_US_METRIC)
    return gdf


def _osm_to_segments(osm_json: Path, aoi_id: str) -> gpd.GeoDataFrame:
    if not osm_json or not osm_json.exists():
        return gpd.GeoDataFrame(columns=["segment_id", "geometry"], crs=CRS_US_METRIC)
    body = json.loads(osm_json.read_text())
    rows = []
    for el in body.get("elements") or []:
        if el.get("type") != "way":
            continue
        pts = el.get("geometry") or []
        if len(pts) < 2:
            continue
        tags = el.get("tags") or {}
        line_wgs = LineString([(p["lon"], p["lat"]) for p in pts])
        rows.append(
            {
                "osmid": str(el.get("id")),
                "highway": tags.get("highway"),
                "name": tags.get("name"),
                "sac_scale": tags.get("sac_scale"),
                "label_sac": SAC_TO_ORDINAL.get(tags.get("sac_scale")),
                "trail_visibility": tags.get("trail_visibility"),
                "osm_surface": tags.get("surface"),
                "geometry": line_wgs,
            }
        )
    if not rows:
        return gpd.GeoDataFrame(columns=["segment_id", "geometry"], crs=CRS_US_METRIC)
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS_WGS84).to_crs(CRS_US_METRIC)
    seg_rows = []
    idx = 0
    for r in gdf.itertuples():
        for seg in _segmentize_line(r.geometry, SEGMENT_MAX_M):
            seg_rows.append(
                {
                    "segment_id": f"us_{aoi_id}_osm_{idx:07d}",
                    "aoi_id": aoi_id,
                    "osmid": r.osmid,
                    "highway": r.highway,
                    "name": r.name,
                    "sac_scale": r.sac_scale,
                    "label_sac": r.label_sac,
                    "trail_visibility": r.trail_visibility,
                    "osm_surface": r.osm_surface,
                    "bearing_deg": _line_bearing(seg),
                    "length_m": float(seg.length),
                    "geom_source": "osm",
                    "geometry": seg,
                }
            )
            idx += 1
    return gpd.GeoDataFrame(seg_rows, geometry="geometry", crs=CRS_US_METRIC)


def _agency_to_segments(gdf: gpd.GeoDataFrame, aoi_id: str, tag: str) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(columns=["segment_id", "geometry"], crs=CRS_US_METRIC)
    seg_rows = []
    idx = 0
    for r in gdf.itertuples():
        for seg in _segmentize_line(r.geometry, SEGMENT_MAX_M):
            seg_rows.append(
                {
                    "segment_id": f"us_{aoi_id}_{tag}_{idx:07d}",
                    "aoi_id": aoi_id,
                    "osmid": None,
                    "highway": "path",
                    "name": r.name,
                    "sac_scale": None,
                    "label_sac": np.nan,
                    "trail_visibility": None,
                    "osm_surface": None,
                    "usfs_trail_class": r.raw_class if tag == "usfs" else None,
                    "usfs_class_digit": r.class_digit if tag == "usfs" else None,
                    "usfs_surface": r.surface if tag == "usfs" else None,
                    "nps_trlclass": r.raw_class if tag == "nps" else None,
                    "nps_class_digit": r.class_digit if tag == "nps" else None,
                    "nps_surface": r.surface if tag == "nps" else None,
                    "bearing_deg": _line_bearing(seg),
                    "length_m": float(seg.length),
                    "geom_source": tag,
                    "geometry": seg,
                }
            )
            idx += 1
    return gpd.GeoDataFrame(seg_rows, geometry="geometry", crs=CRS_US_METRIC)


def _join_agency_to_osm(osm_segs: gpd.GeoDataFrame, agency_gdf: gpd.GeoDataFrame, tag: str) -> gpd.GeoDataFrame:
    cls_col = "usfs_trail_class" if tag == "usfs" else "nps_trlclass"
    dig_col = "usfs_class_digit" if tag == "usfs" else "nps_class_digit"
    surf_col = "usfs_surface" if tag == "usfs" else "nps_surface"
    dist_col = f"{tag}_join_dist_m"

    if osm_segs.empty or agency_gdf.empty:
        osm_segs[cls_col] = None
        osm_segs[dig_col] = None
        osm_segs[surf_col] = None
        osm_segs[dist_col] = np.nan
        return osm_segs

    ag = agency_gdf.copy()
    ag["ag_bearing"] = ag.geometry.apply(_line_bearing)
    joined = gpd.sjoin_nearest(
        osm_segs,
        ag[["raw_class", "class_digit", "surface", "ag_bearing", "geometry"]],
        how="left",
        max_distance=JOIN_BUFFER_M,
        distance_col=dist_col,
    )
    if "index_right" in joined.columns:
        joined = joined.drop(columns=["index_right"])
    joined = joined.sort_values(["segment_id", dist_col], na_position="last")
    joined = joined.drop_duplicates(subset=["segment_id"], keep="first")

    ok = joined["ag_bearing"].isna() | joined["bearing_deg"].isna()
    diffs = [
        _angle_diff(a, b) if pd.notna(a) and pd.notna(b) else np.nan
        for a, b in zip(joined["bearing_deg"], joined["ag_bearing"])
    ]
    diff_s = pd.Series(diffs, index=joined.index)
    aligned = ok | (diff_s <= BEARING_TOL_DEG) | (diff_s >= (180.0 - BEARING_TOL_DEG))
    joined.loc[~aligned, ["raw_class", "class_digit", "surface", dist_col]] = np.nan

    joined = joined.rename(
        columns={"raw_class": cls_col, "class_digit": dig_col, "surface": surf_col}
    ).drop(columns=["ag_bearing"])
    return joined


def _assign_raw_terrain_label(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Populate raw terrain_class, terrain_class_source, and provisional ordinal."""
    out = df.copy()
    t_cls = []
    t_src = []
    t_ord = []
    for r in out.itertuples():
        sac = getattr(r, "sac_scale", None)
        u_dig = getattr(r, "usfs_class_digit", None)
        n_dig = getattr(r, "nps_class_digit", None)
        if pd.notna(sac) and str(sac).strip():
            s = str(sac).strip()
            t_cls.append(f"sac:{s}")
            t_src.append("osm_sac_scale")
            t_ord.append(SAC_TO_ORDINAL.get(s, np.nan))
        elif pd.notna(u_dig) and str(u_dig).strip() in USFS_CLASS_TO_ORDINAL:
            d = str(u_dig).strip()
            t_cls.append(f"usfs_tc:{d}")
            t_src.append("usfs_trail_class")
            t_ord.append(USFS_CLASS_TO_ORDINAL[d])
        elif pd.notna(n_dig) and str(n_dig).strip() in USFS_CLASS_TO_ORDINAL:
            d = str(n_dig).strip()
            t_cls.append(f"nps_tc:{d}")
            t_src.append("nps_trlclass")
            t_ord.append(USFS_CLASS_TO_ORDINAL[d])
        else:
            t_cls.append(None)
            t_src.append(None)
            t_ord.append(np.nan)
    out["terrain_class"] = t_cls
    out["terrain_class_source"] = t_src
    out["label_us_raw"] = t_ord
    out["surface"] = (
        out.get("osm_surface")
        .combine_first(out.get("usfs_surface"))
        .combine_first(out.get("nps_surface"))
    )
    return out


def ingest_us_aoi(aoi: dict, force=False, sleep_s=1.0) -> tuple[gpd.GeoDataFrame, dict]:
    aoi_id = aoi["aoi_id"]
    bbox = aoi["bbox"]
    out_gpkg = US_INTERIM / f"segments_{aoi_id}.gpkg"
    if out_gpkg.exists() and not force:
        gdf = gpd.read_file(out_gpkg)
        return gdf, {
            "aoi_id": aoi_id,
            "n_segments": len(gdf),
            "n_labeled": int(gdf["terrain_class"].notna().sum()) if len(gdf) else 0,
            "status": "cached",
            "error": "",
        }

    errs = []
    usfs_path = US_RAW / "usfs" / f"{aoi_id}.geojson"
    nps_path = US_RAW / "nps" / f"{aoi_id}.geojson"
    osm_path = US_RAW / "osm" / f"{aoi_id}.json"

    try:
        _fetch_arcgis_bbox(
            USFS_TRAILS_URL,
            usfs_path,
            bbox,
            "trail_name,trail_class,trail_surface,trail_type",
            force=force,
        )
    except Exception as exc:
        errs.append(f"usfs:{exc}")

    try:
        _fetch_arcgis_bbox(
            NPS_TRAILS_URL,
            nps_path,
            bbox,
            "TRLNAME,TRLCLASS,TRLSURFACE,TRLTYPE,TRLSTATUS,UNITCODE",
            force=force,
        )
    except Exception as exc:
        errs.append(f"nps:{exc}")

    try:
        _fetch_osm_bbox(osm_path, bbox, force=force)
        if sleep_s > 0:
            time.sleep(sleep_s)
    except Exception as exc:
        errs.append(f"osm:{exc}")

    usfs_gdf = _load_geojson_lines(usfs_path, "usfs")
    nps_gdf = _load_geojson_lines(nps_path, "nps")
    osm_segs = _osm_to_segments(osm_path, aoi_id)

    parts = []
    if not osm_segs.empty:
        joined = _join_agency_to_osm(osm_segs, usfs_gdf, "usfs")
        joined = _join_agency_to_osm(joined, nps_gdf, "nps")
        parts.append(joined)

    # Supplement with USFS/NPS segments that have no OSM segment nearby
    for ag_gdf, tag in ((usfs_gdf, "usfs"), (nps_gdf, "nps")):
        if ag_gdf.empty:
            continue
        ag_segs = _agency_to_segments(ag_gdf, aoi_id, tag)
        if not osm_segs.empty and not ag_segs.empty:
            near = gpd.sjoin_nearest(
                ag_segs[["segment_id", "geometry"]],
                osm_segs[["geometry"]],
                how="left",
                max_distance=20.0,
                distance_col="_d",
            )
            keep_ids = set(near.loc[near["_d"].isna(), "segment_id"])
            ag_segs = ag_segs[ag_segs["segment_id"].isin(keep_ids)].copy()
        if not ag_segs.empty:
            parts.append(ag_segs)

    if not parts:
        return gpd.GeoDataFrame(columns=["segment_id", "geometry"], crs=CRS_US_METRIC), {
            "aoi_id": aoi_id,
            "n_segments": 0,
            "n_labeled": 0,
            "status": "empty",
            "error": "; ".join(errs),
        }

    comb = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS_US_METRIC)
    comb = _assign_raw_terrain_label(comb)

    cols = [
        "segment_id",
        "aoi_id",
        "osmid",
        "highway",
        "name",
        "geom_source",
        "sac_scale",
        "label_sac",
        "usfs_trail_class",
        "nps_trlclass",
        "terrain_class",
        "terrain_class_source",
        "label_us_raw",
        "trail_visibility",
        "surface",
        "bearing_deg",
        "length_m",
        "geometry",
    ]
    for c in cols:
        if c not in comb.columns:
            comb[c] = np.nan
    comb = comb[cols].copy()
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    comb.to_file(out_gpkg, driver="GPKG")

    return comb, {
        "aoi_id": aoi_id,
        "n_segments": len(comb),
        "n_labeled": int(comb["terrain_class"].notna().sum()),
        "n_osm": int((comb["geom_source"] == "osm").sum()),
        "n_usfs_only": int((comb["geom_source"] == "usfs").sum()),
        "n_nps_only": int((comb["geom_source"] == "nps").sum()),
        "status": "ok" if not errs else "partial",
        "error": "; ".join(errs),
    }


def ingest_us_trails(aoi_ids=None, force=False, sleep_s=1.5):
    ensure_dirs()
    out_parquet = PROCESSED / "us_segments_labeled.parquet"
    out_gpkg = PROCESSED / "us_segments_labeled.gpkg"
    report_csv = PROCESSED / "us_aoi_ingest_report.csv"

    aois = [a for a in US_AOIS if (not aoi_ids or a["aoi_id"] in aoi_ids)]
    frames = []
    reports = []
    for aoi in aois:
        print(f"[US trails] {aoi['aoi_id']} ({aoi['name']})...", flush=True)
        gdf, rep = ingest_us_aoi(aoi, force=force, sleep_s=sleep_s)
        reports.append(rep)
        if not gdf.empty:
            frames.append(gdf)
        print(
            f"  -> {rep['n_segments']} segs ({rep['n_labeled']} labeled, status={rep['status']})",
            flush=True,
        )

    pd.DataFrame(reports).to_csv(report_csv, index=False)
    if not frames:
        raise RuntimeError("No U.S. trail segments ingested across AOIs")

    all_segs = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=CRS_US_METRIC)
    write_table(all_segs, out_parquet, gpkg_path=out_gpkg)

    n = len(all_segs)
    n_lab = int(all_segs["terrain_class"].notna().sum())
    summary = {
        "n_aois": len(aois),
        "n_segments": n,
        "n_labeled": n_lab,
        "pct_labeled": round(100.0 * n_lab / max(n, 1), 2),
        "out_parquet": str(out_parquet),
        "out_gpkg": str(out_gpkg),
        "report_csv": str(report_csv),
    }
    write_manifest("us_segments_labeled", **summary)
    return summary
