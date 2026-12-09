#!/bin/bash
#SBATCH --job-name=thm-osm-rebuild
#SBATCH --output=logs/osm_rebuild_match_%j.out
#SBATCH --error=logs/osm_rebuild_match_%j.err
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --partition=batch
#
# Rebuild osm_segments_europe from all interim AOI gpkgs, then rematch photos.
# Review, then: sbatch tools/sbatch_rebuild_osm_and_match.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
source tools/env.sh

PYTHONUNBUFFERED=1 .venv/bin/python - <<'PY'
import pandas as pd
import geopandas as gpd
from pathlib import Path
from trail_hazard_map.data.config_swiss import INTERIM, PROCESSED, CRS_WGS84
from trail_hazard_map.data.ingest_osm_aois import CRS_METRIC
from trail_hazard_map.data.io_util import write_table
from trail_hazard_map.data.paths import write_manifest
from trail_hazard_map.data.match_photos_segments import match_photos_to_segments

interim = INTERIM / "osm_aois"
gpkgs = sorted(interim.glob("segments_*.gpkg"))
aois = pd.read_parquet(PROCESSED / "hiking_region_aois.parquet").set_index("aoi_id")
print(f"loading {len(gpkgs)} AOI gpkgs")
parts = []
for i, p in enumerate(gpkgs):
    aoi_id = p.stem.replace("segments_", "")
    g = gpd.read_file(p)
    if g.empty:
        print(f"  empty {aoi_id}")
        continue
    g = g.set_crs(CRS_METRIC) if g.crs is None else g.to_crs(CRS_METRIC)
    if "aoi_id" not in g.columns:
        g["aoi_id"] = aoi_id
    if "hiking_region" not in g.columns and aoi_id in aois.index:
        g["hiking_region"] = aois.loc[aoi_id, "hiking_region"]
        g["countries"] = aois.loc[aoi_id, "countries"]
    parts.append(g)
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(gpkgs)}")
all_segs = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=CRS_METRIC)
print(f"combined {len(all_segs)} segments, {all_segs.aoi_id.nunique()} aois")
out_parquet = PROCESSED / "osm_segments_europe.parquet"
out_gpkg = PROCESSED / "osm_segments_europe.gpkg"
all_segs.to_parquet(out_parquet, index=False)
all_segs.to_file(out_gpkg, driver="GPKG")
reps = all_segs.geometry.representative_point()
reps_wgs = gpd.GeoSeries(reps, crs=CRS_METRIC).to_crs(CRS_WGS84)
meta = all_segs.drop(columns=["geometry"]).copy()
meta["lon"] = reps_wgs.x.values
meta["lat"] = reps_wgs.y.values
write_table(meta, PROCESSED / "osm_segments_europe_meta.parquet")
write_manifest(
    "osm_segments_europe",
    out=str(out_parquet),
    n_aois=int(all_segs.aoi_id.nunique()),
    n_segments=len(all_segs),
    n_with_sac=int(all_segs.sac_scale.notna().sum()),
    crs=CRS_METRIC,
    note="rebuilt_from_interim_including_luchon_girona",
)
print("rematching photos")
match_photos_to_segments(force=True)
print("done")
PY
