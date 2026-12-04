import json
import math
import time
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import LineString, box
from shapely.ops import substring

from trail_hazard_map.data.config_swiss import (
    AOI_NAME,
    AOI_WGS84,
    CRS_SWISS,
    CRS_WGS84,
    INTERIM,
    OSM_HIGHWAYS,
    OVERPASS_MIRRORS,
    RAW,
    SAC_TO_ORDINAL,
    SEGMENT_MAX_M,
)
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def _overpass_query():
    west, south, east, north = AOI_WGS84
    hw = "|".join(OSM_HIGHWAYS)
    return f"""
[out:json][timeout:180];
(
  way["highway"~"^({hw})$"]({south},{west},{north},{east});
);
out body geom;
"""


def _fetch_overpass(out_json: Path, force=False):
    if out_json.exists() and out_json.stat().st_size > 1000 and not force:
        return out_json
    q = _overpass_query()
    last_err = None
    for url in OVERPASS_MIRRORS:
        for attempt in range(3):
            try:
                r = requests.post(url, data={"data": q}, timeout=240)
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
    raise RuntimeError(f"overpass failed: {last_err}")


def _ways_to_gdf(payload):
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
        raise RuntimeError("no OSM ways returned for AOI")
    return gpd.GeoDataFrame(rows, crs=CRS_WGS84).to_crs(CRS_SWISS)


def _bearing_deg(line: LineString):
    x0, y0 = line.coords[0]
    x1, y1 = line.coords[-1]
    return (math.degrees(math.atan2(x1 - x0, y1 - y0)) + 360.0) % 360.0


def _split_lines(gdf: gpd.GeoDataFrame, max_m: float):
    out_geoms = []
    meta = []
    for row in gdf.itertuples(index=False):
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        parts = [geom] if geom.geom_type == "LineString" else list(geom.geoms)
        base = {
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
    segs = gpd.GeoDataFrame(meta, geometry=out_geoms, crs=CRS_SWISS)
    segs["segment_id"] = [f"{AOI_NAME}_{i:07d}" for i in range(len(segs))]
    segs["length_m"] = segs.geometry.length
    segs["label_sac"] = segs["sac_scale"].map(SAC_TO_ORDINAL)
    return segs


def ingest_osm_segments(force=False):
    ensure_dirs()
    raw_json = RAW / "osm" / f"{AOI_NAME}_paths.json"
    out_gpkg = INTERIM / f"segments_{AOI_NAME}.gpkg"
    if out_gpkg.exists() and not force:
        return out_gpkg

    _fetch_overpass(raw_json, force=force)
    payload = json.loads(raw_json.read_text())
    ways = _ways_to_gdf(payload)
    west, south, east, north = AOI_WGS84
    bbox = (
        gpd.GeoDataFrame(geometry=[box(west, south, east, north)], crs=CRS_WGS84)
        .to_crs(CRS_SWISS)
        .geometry.iloc[0]
    )
    ways = ways[ways.intersects(bbox)].copy()
    print(f"OSM ways in AOI: {len(ways)}")
    segs = _split_lines(ways, SEGMENT_MAX_M)
    keep = [
        "segment_id",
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
    segs[keep].to_file(out_gpkg, driver="GPKG")
    write_manifest(
        "osm_paths",
        source="OpenStreetMap via Overpass",
        license="ODbL",
        aoi=AOI_NAME,
        n_ways=len(ways),
        n_segments=len(segs),
        out=str(out_gpkg),
    )
    return out_gpkg
