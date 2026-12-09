#!/bin/bash
#SBATCH --job-name=thm-osm-aois
#SBATCH --output=logs/osm_aois_%j.out
#SBATCH --error=logs/osm_aois_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --partition=batch
#
# Ingest OSM path/footway/steps for all hiking-region AOIs, then match photos.
# Review, then: sbatch tools/sbatch_ingest_osm_aois.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
source tools/env.sh

PYTHONUNBUFFERED=1 .venv/bin/trail-hazard-map ingest-osm-aois \
  --rebuild-aois \
  --sleep 1.5 \
  --match-photos

echo "Done."
ls -lh data/processed/osm_segments_europe.* data/processed/photos_matched_segments.parquet 2>/dev/null || true
