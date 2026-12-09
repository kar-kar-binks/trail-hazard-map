"""Match C2C / Mapillary photo points to OSM hiking-region segments."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from trail_hazard_map.data.config_swiss import MATCH_DIST_M, PROCESSED
from trail_hazard_map.data.ingest_osm_aois import CRS_METRIC
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

CRS_WGS84 = "EPSG:4326"


def _photo_frames():
    frames = []
    c2c = PROCESSED / "camptocamp_outing_photos.parquet"
    if c2c.exists():
        df = read_table(c2c)
        if "downloaded" in df.columns:
            df = df[df["downloaded"].fillna(False)]
        df = df.dropna(subset=["lon", "lat"]).copy()
        df["photo_source"] = "camptocamp"
        frames.append(df)
    mly = PROCESSED / "mapillary_near_outings.parquet"
    if mly.exists():
        df = read_table(mly).dropna(subset=["lon", "lat"]).copy()
        df["photo_source"] = "mapillary_near_outing"
        if "photo_path" not in df.columns:
            df["photo_path"] = pd.NA
        frames.append(df)
    # Existing Swiss Mapillary GT (already matched, but include for unified table)
    swiss = PROCESSED / "matched_ground_truth_conditions.parquet"
    if swiss.exists():
        df = read_table(swiss).dropna(subset=["lon", "lat"]).copy()
        df["photo_source"] = "mapillary_swiss_gt"
        frames.append(df)
    return frames


def _to_points(df: pd.DataFrame) -> gpd.GeoDataFrame:
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=[Point(xy) for xy in zip(df["lon"], df["lat"])],
        crs=CRS_WGS84,
    )
    return gdf.to_crs(CRS_METRIC)


def match_photos_to_segments(force=False, max_dist_m=MATCH_DIST_M):
    ensure_dirs()
    out_parquet = PROCESSED / "photos_matched_segments.parquet"
    if out_parquet.exists() and not force:
        return out_parquet

    segs_path = PROCESSED / "osm_segments_europe.gpkg"
    if not segs_path.exists():
        raise FileNotFoundError("missing osm_segments_europe.gpkg; run ingest-osm-aois first")
    segs = gpd.read_file(segs_path)
    if segs.crs is None or str(segs.crs) != CRS_METRIC:
        segs = segs.set_crs(CRS_METRIC) if segs.crs is None else segs.to_crs(CRS_METRIC)
    if segs.empty:
        raise RuntimeError("OSM segments table is empty")

    frames = _photo_frames()
    if not frames:
        raise FileNotFoundError("no photo tables found to match")

    photos = pd.concat(frames, ignore_index=True, sort=False)
    if "photo_id" not in photos.columns:
        raise RuntimeError("photo tables missing photo_id")
    photos = photos.drop_duplicates(subset=["photo_id"], keep="first")
    # Drop any prior segment fields so sjoin_nearest can attach OSM segment_id cleanly.
    drop_prior = [
        c
        for c in photos.columns
        if c
        in {
            "segment_id",
            "aoi_id",
            "osmid",
            "highway",
            "sac_scale",
            "label_sac",
            "hiking_region",
            "match_dist_m",
            "matched",
            "geometry",
        }
        or str(c).endswith("_right")
        or str(c).endswith("_left")
    ]
    photos = photos.drop(columns=drop_prior, errors="ignore")
    pts = _to_points(photos)

    seg_cols = [
        c
        for c in [
            "segment_id",
            "aoi_id",
            "osmid",
            "highway",
            "name",
            "sac_scale",
            "label_sac",
            "hiking_region",
            "countries",
            "geometry",
        ]
        if c in segs.columns
    ]
    joined = gpd.sjoin_nearest(
        pts,
        segs[seg_cols].rename(columns={"name": "segment_name"}),
        how="left",
        max_distance=float(max_dist_m),
        distance_col="match_dist_m",
    )
    if "index_right" in joined.columns:
        joined = joined.drop(columns=["index_right"])
    # Normalize possible suffix collisions.
    if "segment_id" not in joined.columns:
        for cand in ("segment_id_right", "segment_id_left"):
            if cand in joined.columns:
                joined = joined.rename(columns={cand: "segment_id"})
                break
    joined = joined.sort_values(["photo_id", "match_dist_m"], na_position="last")
    joined = joined.drop_duplicates(subset=["photo_id"], keep="first")
    joined["matched"] = joined["segment_id"].notna() & joined["match_dist_m"].notna()
    joined["matched"] = joined["matched"] & (joined["match_dist_m"] <= float(max_dist_m))

    out = pd.DataFrame(joined.drop(columns=["geometry"], errors="ignore"))
    write_table(out, out_parquet)
    out.to_csv(PROCESSED / "photos_matched_segments.csv", index=False)
    report = {
        "out": str(out_parquet),
        "n_photos": len(out),
        "n_matched": int(out["matched"].sum()),
        "match_rate": float(out["matched"].mean()) if len(out) else 0.0,
        "max_dist_m": max_dist_m,
        "n_with_sac": int(out.loc[out["matched"], "sac_scale"].notna().sum()) if "sac_scale" in out.columns else 0,
    }
    write_manifest("photos_matched_segments", **report)
    print("Photo–segment match complete")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return out_parquet
