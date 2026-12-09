"""Mapillary on-foot photos near Camptocamp outings that lack C2C images."""

from __future__ import annotations

import json
import math
import os
import time

import mapbox_vector_tile
import mercantile
import pandas as pd
import requests

from trail_hazard_map.data.config_swiss import PROCESSED, RAW
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research"
TILE_ZOOM = 14
DEFAULT_RADIUS_DEG = 0.02  # ~2 km


def _session(token: str):
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    s.params = {"access_token": token}
    return s


def _pixel_to_lonlat(x, y, tile, extent):
    west, south, east, north = mercantile.bounds(tile)
    lon = west + (x / extent) * (east - west)
    lat = north - (y / extent) * (north - south)
    return float(lon), float(lat)


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _tiles_for_point(lon, lat, radius_deg=DEFAULT_RADIUS_DEG):
    return list(
        mercantile.tiles(
            lon - radius_deg,
            lat - radius_deg,
            lon + radius_deg,
            lat + radius_deg,
            zooms=TILE_ZOOM,
        )
    )


def _load_target_outings(countries, max_outings):
    outings_path = PROCESSED / "camptocamp_outings_conditions.parquet"
    if not outings_path.exists():
        outings_path = PROCESSED / "camptocamp_outings.parquet"
    outings = read_table(outings_path)
    outings = outings.dropna(subset=["lon", "lat"]).copy()
    # Prefer outings with no Camptocamp images at all; else those not yet downloaded.
    if "img_count" in outings.columns:
        no_c2c_imgs = outings["img_count"].fillna(0).astype(float) <= 0
        if no_c2c_imgs.any():
            outings = outings[no_c2c_imgs]
        elif "has_c2c_photo" in outings.columns:
            outings = outings[~outings["has_c2c_photo"].fillna(False)]
    elif "has_c2c_photo" in outings.columns:
        outings = outings[~outings["has_c2c_photo"].fillna(False)]
    if countries and "country" in outings.columns:
        want = {c.lower() for c in countries}
        outings = outings[outings["country"].fillna("").str.lower().isin(want)]
    sort_cols, ascending = ["document_id"], [True]
    if "condition_rating_ord" in outings.columns:
        sort_cols = ["condition_rating_ord", "document_id"]
        ascending = [True, True]
    elif "condition_rating" in outings.columns:
        sort_cols = ["condition_rating", "document_id"]
        ascending = [False, True]
    outings = outings.sort_values(by=sort_cols, ascending=ascending, na_position="last")
    return outings.head(int(max_outings))


def _row_from_feat(feat, outing, dist_km):
    pid = feat["photo_id"]
    return {
        "photo_id": f"mly_{pid}",
        "mapillary_id": pid,
        "outing_id": int(outing.document_id),
        "lon": feat["lon"],
        "lat": feat["lat"],
        "captured_at_ms": feat.get("captured_at_ms"),
        "captured_at": pd.to_datetime(feat.get("captured_at_ms"), unit="ms", utc=True, errors="coerce"),
        "sequence_id": feat.get("sequence_id") or "",
        "distance_km": dist_km,
        "mapillary_url": f"https://www.mapillary.com/app/?pKey={pid}",
        "source": "mapillary_near_outing",
        "country": getattr(outing, "country", None),
        "condition_rating": getattr(outing, "condition_rating", None),
        "condition_rating_ord": getattr(outing, "condition_rating_ord", None),
        "outing_date": getattr(outing, "date_start", None) or getattr(outing, "outing_date", None),
        "license": "CC-BY-SA-4.0",
    }


def _from_local_meta(outings, max_photos_per_outing, max_photos, radius_km):
    """Match outings to already-downloaded Mapillary metadata (no API token needed)."""
    meta_files = sorted((RAW / "mapillary").glob("*_on_foot_meta.json"))
    feats = []
    for path in meta_files:
        try:
            images = json.loads(path.read_text())
        except Exception:
            continue
        for im in images:
            geom = im.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if len(coords) < 2:
                continue
            pid = str(im.get("id") or "")
            if not pid:
                continue
            feats.append(
                {
                    "photo_id": pid,
                    "lon": float(coords[0]),
                    "lat": float(coords[1]),
                    "captured_at_ms": im.get("captured_at"),
                    "sequence_id": str(im.get("sequence") or ""),
                }
            )
    if not feats:
        return []
    print(f"Mapillary near-outings: using {len(feats)} cached meta points from {len(meta_files)} files")
    rows = []
    seen_photo = set()
    for outing in outings.itertuples(index=False):
        if len(rows) >= max_photos:
            break
        lon, lat = float(outing.lon), float(outing.lat)
        nearby = []
        for feat in feats:
            dist = _haversine_km(lat, lon, feat["lat"], feat["lon"])
            if dist <= radius_km:
                nearby.append((dist, feat))
        nearby.sort(key=lambda x: x[0])
        got = 0
        for dist, feat in nearby:
            if got >= max_photos_per_outing or len(rows) >= max_photos:
                break
            pid = feat["photo_id"]
            if pid in seen_photo:
                continue
            seen_photo.add(pid)
            got += 1
            rows.append(_row_from_feat(feat, outing, dist))
    return rows


def _from_tiles(outings, token, max_photos_per_outing, max_photos, radius_km):
    session = _session(token)
    radius_deg = max(0.005, float(radius_km) / 111.0)
    rows = []
    seen_photo = set()
    tile_cache = {}

    for i, outing in enumerate(outings.itertuples(index=False)):
        if len(rows) >= max_photos:
            break
        lon, lat = float(outing.lon), float(outing.lat)
        got = 0
        for tile in _tiles_for_point(lon, lat, radius_deg=radius_deg):
            if got >= max_photos_per_outing or len(rows) >= max_photos:
                break
            key = (tile.z, tile.x, tile.y)
            if key not in tile_cache:
                url = (
                    f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/"
                    f"{tile.z}/{tile.x}/{tile.y}"
                )
                try:
                    r = session.get(url, timeout=120)
                    if r.status_code >= 500:
                        time.sleep(1.0)
                        r = session.get(url, timeout=120)
                    if r.status_code != 200 or not r.content:
                        tile_cache[key] = []
                        continue
                    decoded = mapbox_vector_tile.decode(r.content)
                    layer = decoded.get("image") or {}
                    extent = float(layer.get("extent") or 4096)
                    feats = []
                    for feat in layer.get("features") or []:
                        props = feat.get("properties") or {}
                        if props.get("is_pano") is True:
                            continue
                        if props.get("foot") is not True:
                            continue
                        geom = feat.get("geometry") or {}
                        if geom.get("type") != "Point":
                            continue
                        coords = geom.get("coordinates") or []
                        if len(coords) < 2:
                            continue
                        plon, plat = _pixel_to_lonlat(coords[0], coords[1], tile, extent)
                        feats.append(
                            {
                                "photo_id": str(props.get("id")),
                                "lon": plon,
                                "lat": plat,
                                "captured_at_ms": props.get("captured_at"),
                                "sequence_id": str(props.get("sequence") or props.get("seq_id") or ""),
                            }
                        )
                    tile_cache[key] = feats
                    time.sleep(0.05)
                except Exception:
                    tile_cache[key] = []
            for feat in tile_cache[key]:
                if got >= max_photos_per_outing or len(rows) >= max_photos:
                    break
                pid = feat["photo_id"]
                if not pid or pid in seen_photo:
                    continue
                dist = _haversine_km(lat, lon, feat["lat"], feat["lon"])
                if dist > radius_km:
                    continue
                seen_photo.add(pid)
                got += 1
                rows.append(_row_from_feat(feat, outing, dist))
        if i and i % 50 == 0:
            print(f"  outings {i}/{len(outings)}; mapillary photos {len(rows)}")
    return rows


def ingest_mapillary_near_outings(
    force=False,
    max_outings=500,
    max_photos_per_outing=5,
    max_photos=3000,
    countries=("Switzerland",),
    radius_km=2.0,
):
    ensure_dirs()
    token = os.environ.get("MAPILLARY_ACCESS_TOKEN", "").strip().replace("\n", "").replace(" ", "")
    out_parquet = PROCESSED / "mapillary_near_outings.parquet"
    if out_parquet.exists() and not force:
        return out_parquet

    outings = _load_target_outings(countries, max_outings)
    print(f"Mapillary near-outings: {len(outings)} target outings")

    if token:
        rows = _from_tiles(outings, token, max_photos_per_outing, max_photos, radius_km)
        method = "vector_tiles"
    else:
        print("No MAPILLARY_ACCESS_TOKEN; falling back to cached Mapillary meta")
        rows = _from_local_meta(outings, max_photos_per_outing, max_photos, radius_km)
        method = "local_meta"

    df = pd.DataFrame(rows)
    write_table(df, out_parquet)
    if len(df):
        df.to_csv(PROCESSED / "mapillary_near_outings.csv", index=False)
    write_manifest(
        "mapillary_near_outings",
        out=str(out_parquet),
        n_photos=len(df),
        n_outings=int(df["outing_id"].nunique()) if len(df) else 0,
        countries=",".join(countries or []),
        method=method,
    )
    print(f"Mapillary near-outings wrote {len(df)} photos ({method})")
    return out_parquet
