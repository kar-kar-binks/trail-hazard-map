"""Ingest Continental U.S. geotagged trail photos (Mapillary + Wikimedia Commons),
snap to U.S. trail segments, and download QC-pass images in Mattertal format.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import mapbox_vector_tile
import mercantile
import numpy as np
import pandas as pd
import requests
from PIL import Image
from shapely.geometry import Point

from trail_hazard_map.data.config_us import (
    CRS_US_METRIC,
    CRS_WGS84,
    MATCH_DIST_M,
    MIN_SEQ_ON_CORRIDOR,
    PROCESSED,
    US_AOIS,
    US_INTERIM,
    US_MAPILLARY_MAX_IMAGES_PER_AOI,
    US_MAPILLARY_TILE_ZOOM,
    US_PHOTOS_DIR,
    US_PHOTO_DOWNLOAD_MAX,
    US_PHOTO_JPEG_QUALITY,
    US_PHOTO_MAX_SIDE,
    US_RAW,
    US_WIKIMEDIA_GRID_STEP_DEG,
    US_WIKIMEDIA_MAX_PER_AOI,
    US_WIKIMEDIA_RADIUS_M,
    WIKIMEDIA_API_URL,
)
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

USER_AGENT = "trail-hazard-map/0.1 research (US photo ingest; CSCI1430)"
OPEN_LICENSES = ("cc0", "cc-by", "cc by", "public domain", "pd")


def _load_dotenv_token() -> str:
    tok = os.environ.get("MAPILLARY_ACCESS_TOKEN", "").strip()
    if tok:
        return tok.replace("\n", "").replace(" ", "")
    env_file = Path(__file__).resolve().parents[3] / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("MAPILLARY_ACCESS_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _session():
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _pixel_to_lonlat(x, y, tile, extent):
    west, south, east, north = mercantile.bounds(tile)
    lon = west + (x / extent) * (east - west)
    lat = north - (y / extent) * (north - south)
    return float(lon), float(lat)


def ingest_us_mapillary_aoi(aoi: dict, token: str, force=False) -> list[dict]:
    aoi_id = aoi["aoi_id"]
    out_json = US_RAW / "mapillary" / f"{aoi_id}_meta.json"
    if out_json.exists() and out_json.stat().st_size > 2 and not force:
        return json.loads(out_json.read_text())
    if not token:
        return []

    west, south, east, north = aoi["bbox"]
    tiles = list(mercantile.tiles(west, south, east, north, zooms=US_MAPILLARY_TILE_ZOOM))
    print(f"  [Mapillary] {aoi_id}: {len(tiles)} tiles @ z={US_MAPILLARY_TILE_ZOOM}", flush=True)
    session = _session()
    by_id = {}
    for i, tile in enumerate(tiles):
        url = (
            f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/"
            f"{tile.z}/{tile.x}/{tile.y}?access_token={token}"
        )
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 404 or not r.content:
                continue
            if r.status_code >= 500 or r.status_code == 429:
                time.sleep(1.5)
                r = session.get(url, timeout=60)
            if r.status_code != 200 or not r.content:
                continue
            decoded = mapbox_vector_tile.decode(r.content)
        except Exception:
            continue
        layer = decoded.get("image") or {}
        extent = float(layer.get("extent") or 4096)
        for feat in layer.get("features") or []:
            props = feat.get("properties") or {}
            if props.get("is_pano") is True:
                continue
            fid = props.get("id")
            if fid is None:
                continue
            fid_s = str(fid)
            if fid_s in by_id:
                continue
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates")
            if not coords or len(coords) < 2:
                continue
            lon, lat = _pixel_to_lonlat(coords[0], coords[1], tile, extent)
            if not (west <= lon <= east and south <= lat <= north):
                continue
            by_id[fid_s] = {
                "photo_id": f"mly_{fid_s}",
                "raw_id": fid_s,
                "lon": lon,
                "lat": lat,
                "sequence_id": str(props.get("sequence_id") or f"img_{fid_s}"),
                "captured_at_ms": props.get("captured_at"),
                "license": "CC-BY-SA-4.0",
                "source": "mapillary",
                "aoi_id": aoi_id,
                "photo_url": None,
            }
            if len(by_id) >= US_MAPILLARY_MAX_IMAGES_PER_AOI:
                break
        if len(by_id) >= US_MAPILLARY_MAX_IMAGES_PER_AOI:
            break
        if (i + 1) % 250 == 0:
            print(f"    tiles {i+1}/{len(tiles)} -> {len(by_id)} imgs", flush=True)

    rows = list(by_id.values())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows))
    return rows


def ingest_us_wikimedia_aoi(aoi: dict, force=False) -> list[dict]:
    aoi_id = aoi["aoi_id"]
    out_json = US_RAW / "wikimedia" / f"{aoi_id}_meta.json"
    if out_json.exists() and out_json.stat().st_size > 2 and not force:
        return json.loads(out_json.read_text())

    west, south, east, north = aoi["bbox"]
    lats = np.arange(south + US_WIKIMEDIA_GRID_STEP_DEG / 2, north, US_WIKIMEDIA_GRID_STEP_DEG)
    lons = np.arange(west + US_WIKIMEDIA_GRID_STEP_DEG / 2, east, US_WIKIMEDIA_GRID_STEP_DEG)
    session = _session()
    by_id = {}
    print(f"  [Wikimedia] {aoi_id}: {len(lats) * len(lons)} geosearch cells", flush=True)
    for lat_c in lats:
        for lon_c in lons:
            params = {
                "action": "query",
                "format": "json",
                "generator": "geosearch",
                "ggsprimary": "all",
                "ggsnamespace": 6,
                "ggsradius": US_WIKIMEDIA_RADIUS_M,
                "ggscoord": f"{lat_c:.5f}|{lon_c:.5f}",
                "ggslimit": 50,
                "prop": "coordinates|imageinfo",
                "iiprop": "url|extmetadata|timestamp|mime",
                "iiurlwidth": US_PHOTO_MAX_SIDE,
            }
            try:
                r = session.get(WIKIMEDIA_API_URL, params=params, timeout=45)
                if r.status_code != 200:
                    continue
                pages = (r.json().get("query") or {}).get("pages") or {}
            except Exception:
                continue
            for pageid, page in pages.items():
                pid = f"wiki_{pageid}"
                if pid in by_id:
                    continue
                coords = page.get("coordinates") or []
                iinfo = page.get("imageinfo") or []
                if not coords or not iinfo:
                    continue
                ii = iinfo[0]
                mime = str(ii.get("mime") or "").lower()
                if not any(m in mime for m in ("jpeg", "jpg", "png", "webp")):
                    continue
                meta = ii.get("extmetadata") or {}
                lic = str((meta.get("LicenseShortName") or {}).get("value") or "").strip()
                if not any(ok in lic.lower() for ok in OPEN_LICENSES):
                    continue
                thumb = ii.get("thumburl") or ii.get("url")
                if not thumb:
                    continue
                lat = float(coords[0]["lat"])
                lon = float(coords[0]["lon"])
                ts = (meta.get("DateTimeOriginal") or {}).get("value") or ii.get("timestamp")
                by_id[pid] = {
                    "photo_id": pid,
                    "raw_id": str(pageid),
                    "lon": lon,
                    "lat": lat,
                    "sequence_id": f"wiki_{aoi_id}",
                    "captured_at_ms": None,
                    "captured_at_str": str(ts) if ts else None,
                    "license": lic or "CC-BY-SA",
                    "source": "wikimedia_commons",
                    "aoi_id": aoi_id,
                    "photo_url": thumb,
                }
                if len(by_id) >= US_WIKIMEDIA_MAX_PER_AOI:
                    break
            if len(by_id) >= US_WIKIMEDIA_MAX_PER_AOI:
                break
            time.sleep(0.15)
        if len(by_id) >= US_WIKIMEDIA_MAX_PER_AOI:
            break

    rows = list(by_id.values())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows))
    return rows


def match_us_photos_to_segments(aoi_ids=None, force=False) -> pd.DataFrame:
    ensure_dirs()
    token = _load_dotenv_token()
    if not token:
        print("[US photos] WARNING: MAPILLARY_ACCESS_TOKEN not set; Wikimedia-only mode", flush=True)

    aois = [a for a in US_AOIS if (not aoi_ids or a["aoi_id"] in aoi_ids)]
    matched_parts = []
    for aoi in aois:
        aoi_id = aoi["aoi_id"]
        seg_gpkg = US_INTERIM / f"segments_{aoi_id}.gpkg"
        if not seg_gpkg.exists():
            print(f"[US photos] skip {aoi_id}: missing {seg_gpkg.name}", flush=True)
            continue
        segs = gpd.read_file(seg_gpkg)
        if segs.empty:
            continue

        mly_rows = ingest_us_mapillary_aoi(aoi, token=token, force=force)
        wiki_rows = ingest_us_wikimedia_aoi(aoi, force=force)
        all_rows = mly_rows + wiki_rows
        if not all_rows:
            continue

        pdf = pd.DataFrame(all_rows)
        gdf = gpd.GeoDataFrame(
            pdf,
            geometry=[Point(x, y) for x, y in zip(pdf["lon"], pdf["lat"])],
            crs=CRS_WGS84,
        ).to_crs(CRS_US_METRIC)

        seg_cols = [
            "segment_id",
            "osmid",
            "name",
            "highway",
            "sac_scale",
            "label_sac",
            "usfs_trail_class",
            "nps_trlclass",
            "terrain_class",
            "terrain_class_source",
            "label_us_raw",
            "surface",
            "length_m",
            "geometry",
        ]
        avail = [c for c in seg_cols if c in segs.columns]
        joined = gpd.sjoin_nearest(
            gdf,
            segs[avail],
            how="inner",
            max_distance=MATCH_DIST_M,
            distance_col="match_dist_m",
        )
        if "index_right" in joined.columns:
            joined = joined.drop(columns=["index_right"])
        joined = joined.sort_values(["photo_id", "match_dist_m"]).drop_duplicates(
            subset=["photo_id"], keep="first"
        )
        if joined.empty:
            continue

        # QC: Mapillary requires >= MIN_SEQ_ON_CORRIDOR on corridor; Wikimedia singletons pass at <= MATCH_DIST_M
        seq_counts = joined[joined["source"] == "mapillary"]["sequence_id"].value_counts()
        mly_ok = joined["sequence_id"].map(seq_counts).fillna(0) >= MIN_SEQ_ON_CORRIDOR
        wiki_ok = joined["source"] == "wikimedia_commons"
        joined["qc_pass"] = (joined["match_dist_m"] <= MATCH_DIST_M) & (mly_ok | wiki_ok)

        cap_ms = pd.to_numeric(joined.get("captured_at_ms"), errors="coerce")
        dt_ms = pd.to_datetime(cap_ms, unit="ms", utc=True, errors="coerce")
        if "captured_at_str" in joined.columns:
            dt_str = pd.to_datetime(joined["captured_at_str"], utc=True, errors="coerce")
            dt = dt_ms.combine_first(dt_str)
        else:
            dt = dt_ms
        joined["captured_at"] = dt
        joined["capture_date"] = dt.dt.strftime("%Y-%m-%d")
        joined["photo_file"] = joined["photo_id"].astype(str) + ".jpg"
        joined["photo_path"] = joined["photo_file"].apply(lambda f: str(US_PHOTOS_DIR / f))

        qc = joined[joined["qc_pass"]].drop(columns=["geometry"]).copy()
        print(
            f"  [Match] {aoi_id}: {len(all_rows)} raw -> {len(joined)} snapped -> {len(qc)} qc_pass "
            f"(mly={(qc['source']=='mapillary').sum()}, wiki={(qc['source']=='wikimedia_commons').sum()})",
            flush=True,
        )
        if not qc.empty:
            matched_parts.append(qc)

    out_parquet = PROCESSED / "us_matched_ground_truth_qc_pass.parquet"
    out_csv = PROCESSED / "us_matched_ground_truth_qc_pass.csv"
    if matched_parts:
        out = pd.concat(matched_parts, ignore_index=True).drop_duplicates(subset=["photo_id"])
    else:
        out = pd.DataFrame(
            columns=[
                "photo_id",
                "lon",
                "lat",
                "sequence_id",
                "segment_id",
                "match_dist_m",
                "aoi_id",
                "terrain_class",
                "terrain_class_source",
                "label_us_raw",
                "label_sac",
                "sac_scale",
                "usfs_trail_class",
                "nps_trlclass",
                "license",
                "source",
                "qc_pass",
                "osmid",
                "name",
                "highway",
                "surface",
                "length_m",
                "photo_url",
                "photo_file",
                "photo_path",
                "captured_at_ms",
                "captured_at",
                "capture_date",
            ]
        )

    write_table(out, out_parquet)
    out.to_csv(out_csv, index=False)
    by_src = out["source"].value_counts().to_dict() if len(out) else {}
    write_manifest(
        "us_matched_ground_truth_qc_pass",
        n_photos_qc_pass=len(out),
        by_source=json.dumps(by_src),
        n_segments=int(out["segment_id"].nunique()) if len(out) else 0,
        out=str(out_parquet),
    )
    return out


def _save_jpeg(raw: bytes, dest: Path) -> bool:
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((US_PHOTO_MAX_SIDE, US_PHOTO_MAX_SIDE))
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.save(dest, format="JPEG", quality=US_PHOTO_JPEG_QUALITY, optimize=True)
        return dest.exists() and dest.stat().st_size > 1000
    except Exception:
        return False


def download_us_photos(df: pd.DataFrame, max_download=US_PHOTO_DOWNLOAD_MAX, workers=6) -> dict:
    if df is None or df.empty:
        return {"downloaded": 0, "exists": 0, "failed": 0}
    US_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    token = _load_dotenv_token()
    session = _session()

    sub = df.head(max_download).copy()
    stats = {"downloaded": 0, "exists": 0, "failed": 0}

    def _one(row):
        dest = US_PHOTOS_DIR / f"{row.photo_id}.jpg"
        if dest.exists() and dest.stat().st_size > 1000:
            return "exists"
        url = getattr(row, "photo_url", None)
        try:
            if row.source == "mapillary":
                if not token:
                    return "failed"
                raw_id = getattr(row, "raw_id", None) or str(row.photo_id).replace("mly_", "")
                meta_r = session.get(
                    f"https://graph.mapillary.com/{raw_id}",
                    params={"fields": "thumb_1024_url,thumb_256_url", "access_token": token},
                    timeout=30,
                )
                if meta_r.status_code != 200:
                    return "failed"
                j = meta_r.json()
                url = j.get("thumb_1024_url") or j.get("thumb_256_url")
            if not url or not isinstance(url, str):
                return "failed"
            r = session.get(url, timeout=45)
            if r.status_code != 200 or len(r.content) < 2000:
                return "failed"
            return "downloaded" if _save_jpeg(r.content, dest) else "failed"
        except Exception:
            return "failed"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, row) for row in sub.itertuples()]
        for i, fut in enumerate(as_completed(futs), 1):
            stats[fut.result()] += 1
            if i % 500 == 0:
                print(f"  [Download] {i}/{len(sub)} -> {stats}", flush=True)

    write_manifest("us_photos_download", **stats, total_attempted=len(sub))
    print(f"[US photos download] {stats}", flush=True)
    return stats
