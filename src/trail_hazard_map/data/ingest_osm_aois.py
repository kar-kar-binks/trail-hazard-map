"""Ingest OSM hiking paths for Camptocamp hiking-region AOIs."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import LineString, box
from shapely.ops import substring

from trail_hazard_map.data.build_hiking_aois import build_hiking_aois
from trail_hazard_map.data.config_swiss import (
    CRS_WGS84,
    INTERIM,
    OSM_HIGHWAYS,
    OVERPASS_MIRRORS,
    PROCESSED,
    RAW,
    SAC_TO_ORDINAL,
    SEGMENT_MAX_M,
)
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

# Europe equal-area metric CRS (not Swiss LV95).
CRS_METRIC = "EPSG:3035"
USER_AGENT = "trail-hazard-map/0.1 research (OSM Overpass)"


def _overpass_query(west, south, east, north):
    hw = "|".join(OSM_HIGHWAYS)
    return f"""
[out:json][timeout:180];
(
  way["highway"~"^({hw})$"]({south},{west},{north},{east});
);
out body geom;
"""


def _fetch_overpass(out_json: Path, west, south, east, north, force=False):
    if out_json.exists() and out_json.stat().st_size > 1000 and not force:
        return out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    q = _overpass_query(west, south, east, north)
    last_err = None
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    for url in OVERPASS_MIRRORS:
        for attempt in range(3):
            try:
                r = session.post(url, data={"data": q}, timeout=300)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(8 * (attempt + 1))
                    continue
                r.raise_for_status()
                payload = r.json()
                if "elements" not in payload:
                    raise ValueError("overpass response missing elements")
                out_json.write_text(json.dumps(payload))
                return out_json
            except Exception as e:
                last_err = e
                time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"overpass failed for {out_json.name}: {last_err}")


def _ways_to_gdf(payload) -> gpd.GeoDataFrame:
    rows = []
    for el in payload.get("elements", []):
        if el.get("type") != "way":
            continue
        geom = el.get("geometry") or []
        if len(geom) < 2:
            continue
        tags = el.get("tags") or {}
        hwy = tags.get("highway")
        if hwy not in OSM_HIGHWAYS:
            continue
        coords = [(p["lon"], p["lat"]) for p in geom]
        rows.append(
            {
                "osmid": el["id"],
                "highway": hwy,
                "name": tags.get("name"),
                "sac_scale": tags.get("sac_scale"),
                "trail_visibility": tags.get("trail_visibility"),
                "surface": tags.get("surface"),
                "geometry": LineString(coords),
            }
        )
    if not rows:
        return gpd.GeoDataFrame(
            columns=["osmid", "highway", "name", "sac_scale", "trail_visibility", "surface", "geometry"],
            geometry="geometry",
            crs=CRS_WGS84,
        )
    return gpd.GeoDataFrame(rows, crs=CRS_WGS84)


def _bearing_deg(line: LineString):
    x0, y0 = line.coords[0]
    x1, y1 = line.coords[-1]
    return (math.degrees(math.atan2(x1 - x0, y1 - y0)) + 360.0) % 360.0


def _split_lines(gdf: gpd.GeoDataFrame, max_m: float, aoi_id: str) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gpd.GeoDataFrame(
            columns=[
                "segment_id",
                "aoi_id",
                "osmid",
                "highway",
                "name",
                "sac_scale",
                "label_sac",
                "trail_visibility",
                "surface",
                "bearing_deg",
                "length_m",
                "geometry",
            ],
            geometry="geometry",
            crs=CRS_METRIC,
        )
    metric = gdf.to_crs(CRS_METRIC)
    out_geoms = []
    meta = []
    for row in metric.itertuples(index=False):
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        parts = [geom] if geom.geom_type == "LineString" else list(geom.geoms)
        base = {
            "aoi_id": aoi_id,
            "osmid": row.osmid,
            "highway": row.highway,
            "name": row.name,
            "sac_scale": row.sac_scale,
            "trail_visibility": row.trail_visibility,
            "surface": row.surface,
        }
        for part in parts:
            length = part.length
            if length <= max_m:
                out_geoms.append(part)
                d = dict(base)
                d["bearing_deg"] = _bearing_deg(part)
                meta.append(d)
                continue
            n = max(1, int(math.ceil(length / max_m)))
            step = length / n
            for i in range(n):
                a = i * step
                b = min(length, (i + 1) * step)
                if b - a < 0.5:
                    continue
                seg = substring(part, a, b)
                if seg is None or seg.is_empty or seg.length < 0.5:
                    continue
                if seg.geom_type != "LineString":
                    continue
                out_geoms.append(seg)
                d = dict(base)
                d["bearing_deg"] = _bearing_deg(seg)
                meta.append(d)
    segs = gpd.GeoDataFrame(meta, geometry=out_geoms, crs=CRS_METRIC)
    segs["segment_id"] = [f"{aoi_id}_{i:07d}" for i in range(len(segs))]
    segs["length_m"] = segs.geometry.length
    segs["label_sac"] = segs["sac_scale"].map(SAC_TO_ORDINAL)
    return segs


def ingest_osm_aois(
    force=False,
    max_aois=None,
    aoi_ids=None,
    rebuild_aois=False,
    sleep_s=1.0,
):
    ensure_dirs()
    aois_path = build_hiking_aois(force=rebuild_aois)
    aois = read_table(aois_path)
    if aoi_ids:
        want = set(aoi_ids)
        aois = aois[aois["aoi_id"].isin(want)]
    if max_aois is not None:
        aois = aois.head(int(max_aois))

    raw_dir = RAW / "osm" / "aois"
    interim_dir = INTERIM / "osm_aois"
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    parts = []
    reports = []
    for i, aoi in enumerate(aois.itertuples(index=False)):
        aoi_id = aoi.aoi_id
        west, south, east, north = float(aoi.west), float(aoi.south), float(aoi.east), float(aoi.north)
        raw_json = raw_dir / f"{aoi_id}.json"
        out_gpkg = interim_dir / f"segments_{aoi_id}.gpkg"
        print(f"[{i+1}/{len(aois)}] OSM AOI {aoi_id} ({aoi.n_outings} outings) bbox=({west:.3f},{south:.3f},{east:.3f},{north:.3f})")
        try:
            if out_gpkg.exists() and not force:
                segs = gpd.read_file(out_gpkg)
            else:
                _fetch_overpass(raw_json, west, south, east, north, force=force)
                payload = json.loads(raw_json.read_text())
                ways = _ways_to_gdf(payload)
                bbox = box(west, south, east, north)
                if len(ways):
                    ways = ways[ways.intersects(bbox)].copy()
                print(f"  ways={len(ways)}")
                segs = _split_lines(ways, SEGMENT_MAX_M, aoi_id=aoi_id)
                keep = [
                    "segment_id",
                    "aoi_id",
                    "osmid",
                    "highway",
                    "name",
                    "sac_scale",
                    "label_sac",
                    "trail_visibility",
                    "surface",
                    "bearing_deg",
                    "length_m",
                    "geometry",
                ]
                if len(segs):
                    segs[keep].to_file(out_gpkg, driver="GPKG")
                else:
                    # empty placeholder
                    gpd.GeoDataFrame(columns=keep, geometry="geometry", crs=CRS_METRIC).to_file(
                        out_gpkg, driver="GPKG"
                    )
                time.sleep(float(sleep_s))
            segs = segs.copy()
            segs["hiking_region"] = aoi.hiking_region
            segs["countries"] = aoi.countries
            parts.append(segs)
            reports.append(
                {
                    "aoi_id": aoi_id,
                    "n_segments": len(segs),
                    "n_with_sac": int(segs["sac_scale"].notna().sum()) if len(segs) else 0,
                }
            )
            print(f"  segments={len(segs)} with_sac={reports[-1]['n_with_sac']}")
        except Exception as exc:
            print(f"  FAIL {aoi_id}: {exc}")
            reports.append({"aoi_id": aoi_id, "n_segments": 0, "n_with_sac": 0, "error": str(exc)})

    out_parquet = PROCESSED / "osm_segments_europe.parquet"
    out_gpkg = PROCESSED / "osm_segments_europe.gpkg"
    if not parts:
        raise RuntimeError("no OSM AOI segments ingested")
    # Align CRS
    parts = [p.to_crs(CRS_METRIC) if p.crs and str(p.crs) != CRS_METRIC else p for p in parts]
    new_segs = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS_METRIC)

    # Partial runs (aoi_ids / max_aois): merge into existing combined table instead of replacing.
    partial = bool(aoi_ids) or (max_aois is not None)
    if partial and out_parquet.exists():
        old = gpd.read_parquet(out_parquet)
        if old.crs is None:
            old = old.set_crs(CRS_METRIC)
        else:
            old = old.to_crs(CRS_METRIC)
        updated = set(new_segs["aoi_id"].unique())
        kept = old[~old["aoi_id"].isin(updated)]
        all_segs = gpd.GeoDataFrame(
            pd.concat([kept, new_segs], ignore_index=True),
            geometry="geometry",
            crs=CRS_METRIC,
        )
        print(f"Merged partial AOIs {sorted(updated)} into existing table ({len(kept)} kept + {len(new_segs)} new)")
    else:
        all_segs = new_segs

    all_segs.to_parquet(out_parquet, index=False)
    all_segs.to_file(out_gpkg, driver="GPKG")
    # Representative points in WGS84 (avoids geographic-centroid warning).
    reps = all_segs.geometry.representative_point()
    reps_wgs = gpd.GeoSeries(reps, crs=CRS_METRIC).to_crs(CRS_WGS84)
    meta = all_segs.drop(columns=["geometry"]).copy()
    meta["lon"] = reps_wgs.x.values
    meta["lat"] = reps_wgs.y.values
    write_table(meta, PROCESSED / "osm_segments_europe_meta.parquet")
    rep = pd.DataFrame(reports)
    rep_path = PROCESSED / "osm_aoi_ingest_report.csv"
    if partial and rep_path.exists():
        prev = pd.read_csv(rep_path)
        prev = prev[~prev["aoi_id"].isin(rep["aoi_id"])]
        rep = pd.concat([prev, rep], ignore_index=True)
    rep.to_csv(rep_path, index=False)
    write_manifest(
        "osm_segments_europe",
        out=str(out_parquet),
        n_aois=int(all_segs["aoi_id"].nunique()),
        n_segments=len(all_segs),
        n_with_sac=int(all_segs["sac_scale"].notna().sum()) if len(all_segs) else 0,
        crs=CRS_METRIC,
    )
    print(
        f"OSM Europe segments: {len(all_segs)} across {all_segs['aoi_id'].nunique()} AOIs -> {out_parquet}"
    )
    return out_parquet
