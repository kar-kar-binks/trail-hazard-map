import json
import os
import time
from pathlib import Path

import mapbox_vector_tile
import mercantile
import requests

from trail_hazard_map.data.config_swiss import AOI_NAME, AOI_WGS84, RAW
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

TILE_ZOOM = 14
MAX_IMAGES = 30000


def _pixel_to_lonlat(x, y, tile, extent):
    west, south, east, north = mercantile.bounds(tile)
    lon = west + (x / extent) * (east - west)
    lat = north - (y / extent) * (north - south)
    return float(lon), float(lat)


def ingest_mapillary(force=False):
    ensure_dirs()
    token = os.environ.get("MAPILLARY_ACCESS_TOKEN", "").strip().replace("\n", "").replace(" ", "")
    out_json = RAW / "mapillary" / f"{AOI_NAME}_on_foot_meta.json"
    if out_json.exists() and not force and out_json.stat().st_size > 2:
        return out_json
    if not token:
        out_json.write_text("[]")
        write_manifest(
            "mapillary",
            status="skipped_no_token",
            note="set MAPILLARY_ACCESS_TOKEN to pull image metadata",
            out=str(out_json),
        )
        return None

    west, south, east, north = AOI_WGS84
    tiles = list(mercantile.tiles(west, south, east, north, zooms=TILE_ZOOM))
    print(f"Mapillary: {len(tiles)} vector tiles at z={TILE_ZOOM}")
    session = requests.Session()
    by_id = {}
    n_foot = 0
    for i, tile in enumerate(tiles):
        url = (
            f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/"
            f"{tile.z}/{tile.x}/{tile.y}?access_token={token}"
        )
        r = session.get(url, timeout=120)
        if r.status_code >= 500:
            time.sleep(1.5)
            r = session.get(url, timeout=120)
        r.raise_for_status()
        if not r.content:
            continue
        decoded = mapbox_vector_tile.decode(r.content)
        layer = decoded.get("image") or {}
        extent = float(layer.get("extent") or 4096)
        for feat in layer.get("features") or []:
            props = feat.get("properties") or {}
            if props.get("is_pano") is True:
                continue
            if props.get("foot") is not True:
                continue
            foot = True
            geom = feat.get("geometry") or {}
            if geom.get("type") != "Point":
                continue
            coords = geom.get("coordinates") or []
            if len(coords) < 2:
                continue
            lon, lat = _pixel_to_lonlat(coords[0], coords[1], tile, extent)
            if not (west <= lon <= east and south <= lat <= north):
                continue
            iid = str(props.get("id"))
            if not iid or iid in by_id:
                continue
            by_id[iid] = {
                "id": iid,
                "captured_at": props.get("captured_at"),
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "compass_angle": props.get("compass_angle"),
                "is_pano": bool(props.get("is_pano")),
                "sequence": props.get("sequence_id"),
                "foot": True if foot is True else None,
                "quality_score": props.get("quality_score"),
            }
            if foot is True:
                n_foot += 1
        if (i + 1) % 5 == 0 or i == len(tiles) - 1:
            print(f"  tile {i+1}/{len(tiles)} images={len(by_id)} foot_true={n_foot}")
        if len(by_id) >= MAX_IMAGES:
            break
        time.sleep(0.02)

    images = list(by_id.values())
    out_json.write_text(json.dumps(images))
    write_manifest(
        "mapillary",
        status="ok",
        n_images=len(images),
        n_foot_true=n_foot,
        n_tiles=len(tiles),
        method="vector_tiles_mly1_public",
        out=str(out_json),
    )
    print(f"Mapillary: wrote {len(images)} images -> {out_json}")
    return out_json
