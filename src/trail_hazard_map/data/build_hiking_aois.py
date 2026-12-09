"""Build hiking-region AOI bboxes from Camptocamp outing area_titles."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from trail_hazard_map.data.config_swiss import PROCESSED
from trail_hazard_map.data.io_util import read_table, write_table
from trail_hazard_map.data.paths import ensure_dirs, write_manifest

# Degrees of padding around outing clusters (~5–6 km).
DEFAULT_PAD_DEG = 0.05
MIN_OUTINGS = 20
MAX_SPAN_DEG = 2.5  # drop absurdly huge leaf labels


def _slug(name: str) -> str:
    s = name.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")[:80] or "region"


def _leaf_region(area_titles: str) -> str:
    parts = [p.strip() for p in str(area_titles or "").split("|") if p.strip()]
    return parts[-1] if parts else ""


def build_hiking_aois(
    force=False,
    pad_deg=DEFAULT_PAD_DEG,
    min_outings=MIN_OUTINGS,
    max_span_deg=MAX_SPAN_DEG,
):
    ensure_dirs()
    out_parquet = PROCESSED / "hiking_region_aois.parquet"
    out_csv = PROCESSED / "hiking_region_aois.csv"
    if out_parquet.exists() and not force:
        return out_parquet

    outings_path = PROCESSED / "camptocamp_outings_conditions.parquet"
    if not outings_path.exists():
        outings_path = PROCESSED / "camptocamp_outings.parquet"
    df = read_table(outings_path).dropna(subset=["lon", "lat"]).copy()
    df["hiking_region"] = df["area_titles"].map(_leaf_region)
    df = df[df["hiking_region"].str.len() > 0]

    rows = []
    for region, g in df.groupby("hiking_region"):
        n = len(g)
        if n < int(min_outings):
            continue
        west, east = float(g["lon"].min()), float(g["lon"].max())
        south, north = float(g["lat"].min()), float(g["lat"].max())
        if (east - west) > max_span_deg or (north - south) > max_span_deg:
            continue
        pad = float(pad_deg)
        west_p = west - pad
        east_p = east + pad
        south_p = south - pad
        north_p = north + pad
        countries = ",".join(sorted(g["country"].dropna().astype(str).unique()))
        slug = _slug(region)
        rows.append(
            {
                "aoi_id": slug,
                "hiking_region": region,
                "countries": countries,
                "n_outings": n,
                "west": west_p,
                "south": south_p,
                "east": east_p,
                "north": north_p,
                "center_lon": float(g["lon"].mean()),
                "center_lat": float(g["lat"].mean()),
                "span_lon_deg": east - west,
                "span_lat_deg": north - south,
            }
        )

    aois = pd.DataFrame(rows).sort_values(["n_outings", "aoi_id"], ascending=[False, True])
    # Disambiguate duplicate slugs.
    seen = {}
    ids = []
    for aoi_id in aois["aoi_id"]:
        if aoi_id not in seen:
            seen[aoi_id] = 0
            ids.append(aoi_id)
        else:
            seen[aoi_id] += 1
            ids.append(f"{aoi_id}_{seen[aoi_id]}")
    aois["aoi_id"] = ids

    write_table(aois, out_parquet)
    aois.to_csv(out_csv, index=False)
    write_manifest(
        "hiking_region_aois",
        out=str(out_parquet),
        n_aois=len(aois),
        min_outings=min_outings,
        pad_deg=pad_deg,
        max_span_deg=max_span_deg,
    )
    print(f"Hiking AOIs: {len(aois)} regions (min_outings={min_outings})")
    print(aois[["aoi_id", "n_outings", "countries"]].head(10).to_string(index=False))
    return out_parquet
