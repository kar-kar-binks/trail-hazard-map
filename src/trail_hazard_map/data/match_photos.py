import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from trail_hazard_map.data.config_swiss import (
    CRS_SWISS,
    CRS_WGS84,
    MATCH_DIST_M,
    MIN_SEQ_ON_CORRIDOR,
    PROCESSED,
    RAW,
)
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def _load_photos(path: Path):
    if not path or not path.exists():
        raw = []
    else:
        raw = json.loads(path.read_text())
        if isinstance(raw, dict):
            raw = raw.get("data") or []
    rows = []
    for im in raw:
        if im.get("is_pano") is True:
            continue
        geom = im.get("geometry") or {}
        coords = geom.get("coordinates")
        if not coords or len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        seq = im.get("sequence")
        if isinstance(seq, dict):
            seq = seq.get("id")
        captured_ms = im.get("captured_at")
        try:
            captured_ms = int(captured_ms) if captured_ms is not None else None
        except (TypeError, ValueError):
            captured_ms = None
        rows.append(
            {
                "photo_id": str(im.get("id")),
                "lon": lon,
                "lat": lat,
                "sequence_id": str(seq) if seq is not None else f"img_{im.get('id')}",
                "captured_at_ms": captured_ms,
                "captured_at": pd.to_datetime(captured_ms, unit="ms", utc=True) if captured_ms is not None else pd.NaT,
                "license": "CC-BY-SA-4.0",
                "source": "mapillary",
                "thumb_url": im.get("thumb_256_url"),
            }
        )
    if not rows:
        return gpd.GeoDataFrame(
            columns=[
                "photo_id",
                "lon",
                "lat",
                "sequence_id",
                "captured_at_ms",
                "captured_at",
                "license",
                "source",
                "geometry",
            ],
            geometry="geometry",
            crs=CRS_WGS84,
        )
    gdf = gpd.GeoDataFrame(
        rows,
        geometry=[Point(r["lon"], r["lat"]) for r in rows],
        crs=CRS_WGS84,
    )
    return gdf.to_crs(CRS_SWISS)


def _demo_photos_along_segments(segments: gpd.GeoDataFrame, n_per_class=40, seed=7):
    rng = np.random.default_rng(seed)
    labeled = segments[segments["label_swiss"].notna()].copy()
    if labeled.empty:
        return gpd.GeoDataFrame(columns=["photo_id", "lon", "lat", "sequence_id", "license", "source", "geometry"], crs=CRS_SWISS)
    rows = []
    pid = 0
    for cls, grp in labeled.groupby("label_swiss"):
        take = grp.sample(n=min(n_per_class, len(grp)), random_state=int(seed + cls))
        for _, seg in take.iterrows():
            geom = seg.geometry
            t = float(rng.uniform(0.2, 0.8))
            pt = geom.interpolate(t, normalized=True)
            noise = float(rng.normal(0, 5.0))
            ang = math.radians(float(seg.get("bearing_deg") or 0.0) + 90.0)
            pt = Point(pt.x + noise * math.sin(ang), pt.y + noise * math.cos(ang))
            seq = f"demo_seq_{int(cls)}_{seg['segment_id']}"
            wgs = gpd.GeoSeries([pt], crs=CRS_SWISS).to_crs(CRS_WGS84).iloc[0]
            for k in range(MIN_SEQ_ON_CORRIDOR):
                rows.append(
                    {
                        "photo_id": f"demo_{pid:06d}",
                        "lon": wgs.x,
                        "lat": wgs.y,
                        "sequence_id": seq,
                        "license": "demo",
                        "source": "demo_gps_along_labeled_segment",
                        "geometry": pt,
                    }
                )
                pid += 1
                t2 = min(0.95, t + 0.05 * (k + 1))
                pt = geom.interpolate(t2, normalized=True)
                pt = Point(pt.x + noise * math.sin(ang), pt.y + noise * math.cos(ang))
                wgs = gpd.GeoSeries([pt], crs=CRS_SWISS).to_crs(CRS_WGS84).iloc[0]
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS_SWISS)


def match_photos(segments_path=None, photos_path=None, use_demo_if_empty=True, force=False):
    ensure_dirs()
    segments_path = segments_path or (PROCESSED / "segments_labeled.gpkg")
    out_parquet = PROCESSED / "ground_truth.parquet"
    if out_parquet.exists() and not force:
        return out_parquet

    segs = gpd.read_file(segments_path)
    from trail_hazard_map.data.config_swiss import AOI_NAME

    photos_path = photos_path or (RAW / "mapillary" / f"{AOI_NAME}_on_foot_meta.json")
    photos = _load_photos(photos_path)
    used_demo = False
    if photos.empty and use_demo_if_empty:
        photos = _demo_photos_along_segments(segs)
        used_demo = True
    if photos.empty:
        empty = pd.DataFrame(
            columns=[
                "photo_id",
                "lon",
                "lat",
                "sequence_id",
                "segment_id",
                "match_dist_m",
                "label_swiss",
                "label_sac",
                "label_conflict",
                "license",
                "source",
                "qc_pass",
            ]
        )
        write_table(empty, out_parquet)
        write_manifest("ground_truth", status="empty", out=str(out_parquet))
        return out_parquet

    matched = gpd.sjoin_nearest(
        photos,
        segs[["segment_id", "label_swiss", "label_sac", "label_conflict", "swiss_class", "geometry"]],
        how="left",
        max_distance=MATCH_DIST_M,
        distance_col="match_dist_m",
    )
    if "index_right" in matched.columns:
        matched = matched.drop(columns=["index_right"])

    matched = matched.sort_values(["photo_id", "match_dist_m"], na_position="last")
    matched = matched.drop_duplicates(subset=["photo_id"], keep="first")

    wgs = matched.to_crs(CRS_WGS84)
    matched["lon"] = wgs.geometry.x
    matched["lat"] = wgs.geometry.y

    corridor = (
        matched.dropna(subset=["sequence_id", "segment_id"])
        .groupby(["sequence_id", "segment_id"])
        .size()
        .rename("n_on_seg")
        .reset_index()
    )
    matched = matched.merge(corridor, on=["sequence_id", "segment_id"], how="left")
    matched["n_on_seg"] = matched["n_on_seg"].fillna(0).astype(int)
    matched["qc_pass"] = (
        matched["segment_id"].notna()
        & matched["label_swiss"].notna()
        & (matched["match_dist_m"] <= MATCH_DIST_M)
        & (matched["n_on_seg"] >= MIN_SEQ_ON_CORRIDOR)
        & (~matched["label_conflict"].fillna(False))
    )

    if "thumb_url" not in matched.columns:
        matched["thumb_url"] = None
    if "captured_at_ms" not in matched.columns:
        matched["captured_at_ms"] = pd.NA
    if "captured_at" not in matched.columns:
        matched["captured_at"] = pd.NaT
    cols = [
        "photo_id",
        "lon",
        "lat",
        "sequence_id",
        "captured_at_ms",
        "captured_at",
        "segment_id",
        "match_dist_m",
        "label_swiss",
        "label_sac",
        "label_conflict",
        "license",
        "source",
        "thumb_url",
        "qc_pass",
    ]
    out = matched[[c for c in cols if c in matched.columns]].copy()
    out["label_swiss"] = out["label_swiss"].astype("Int64")
    out["label_sac"] = out["label_sac"].astype("Int64")
    written = write_table(out, out_parquet)
    if Path(written).suffix != ".parquet":
        out_parquet = Path(written)
    write_manifest(
        "ground_truth",
        n_photos=len(out),
        n_qc_pass=int(out["qc_pass"].sum()),
        used_demo_photos=used_demo,
        out=str(out_parquet),
    )
    return out_parquet
