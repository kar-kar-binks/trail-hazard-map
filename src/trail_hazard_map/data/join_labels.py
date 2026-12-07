import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from trail_hazard_map.data.config_swiss import (
    AOI_NAME,
    BEARING_TOL_DEG,
    INTERIM,
    JOIN_BUFFER_M,
    PROCESSED,
)
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def _angle_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def join_labels(swiss_path=None, segments_path=None, force=False):
    ensure_dirs()
    swiss_path = swiss_path or (INTERIM / f"swiss_trails_{AOI_NAME}.gpkg")
    segments_path = segments_path or (INTERIM / f"segments_{AOI_NAME}.gpkg")
    out_parquet = PROCESSED / "segments_labeled.parquet"
    out_gpkg = PROCESSED / "segments_labeled.gpkg"
    if out_parquet.exists() and not force:
        return out_parquet

    swiss = gpd.read_file(swiss_path)
    segs = gpd.read_file(segments_path)
    swiss = swiss[swiss.geometry.notna() & ~swiss.geometry.is_empty].copy()
    swiss = swiss[swiss["label_swiss"].notna()].copy()
    swiss["swiss_bearing"] = swiss.geometry.apply(
        lambda g: (math.degrees(math.atan2(g.coords[-1][0] - g.coords[0][0], g.coords[-1][1] - g.coords[0][1])) + 360.0)
        % 360.0
        if g.geom_type == "LineString" and len(g.coords) >= 2
        else np.nan
    )

    joined = gpd.sjoin_nearest(
        segs,
        swiss[["swiss_class", "label_swiss", "swiss_bearing", "geometry"]],
        how="left",
        max_distance=JOIN_BUFFER_M,
        distance_col="join_dist_m",
    )
    if "index_right" in joined.columns:
        joined = joined.drop(columns=["index_right"])
    joined = joined.sort_values(["segment_id", "join_dist_m"], na_position="last")
    joined = joined.drop_duplicates(subset=["segment_id"], keep="first")

    ok_bearing = joined["swiss_bearing"].isna() | joined["bearing_deg"].isna()
    diff = [
        _angle_diff(a, b) if pd.notna(a) and pd.notna(b) else np.nan
        for a, b in zip(joined["bearing_deg"], joined["swiss_bearing"])
    ]
    joined["bearing_diff_deg"] = diff
    aligned = ok_bearing | (joined["bearing_diff_deg"] <= BEARING_TOL_DEG) | (
        joined["bearing_diff_deg"] >= (180.0 - BEARING_TOL_DEG)
    )
    joined.loc[~aligned, ["swiss_class", "label_swiss", "join_dist_m"]] = np.nan

    if "label_sac" not in joined.columns:
        joined["label_sac"] = np.nan
    conflict = (
        joined["label_swiss"].notna()
        & joined["label_sac"].notna()
        & ((joined["label_swiss"] - joined["label_sac"]).abs() >= 2)
    )
    joined["label_conflict"] = conflict.fillna(False)

    cols = [
        "segment_id",
        "osmid",
        "highway",
        "name",
        "sac_scale",
        "label_sac",
        "swiss_class",
        "label_swiss",
        "join_dist_m",
        "bearing_deg",
        "bearing_diff_deg",
        "label_conflict",
        "trail_visibility",
        "surface",
        "length_m",
        "geometry",
    ]
    for c in cols:
        if c not in joined.columns:
            joined[c] = np.nan
    out = joined[cols].copy()
    written = write_table(out, out_parquet, gpkg_path=out_gpkg)
    if Path(written).suffix != ".parquet":
        out_parquet = Path(written)

    n = len(out)
    n_lab = int(out["label_swiss"].notna().sum())
    write_manifest(
        "segments_labeled",
        n_segments=n,
        n_labeled_swiss=n_lab,
        pct_labeled=round(100.0 * n_lab / max(n, 1), 2),
        n_conflict=int(out["label_conflict"].sum()),
        out=str(out_parquet),
    )
    return out_parquet
