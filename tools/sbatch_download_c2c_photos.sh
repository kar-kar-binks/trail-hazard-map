#!/bin/bash
#SBATCH --job-name=thm-c2c-photos
#SBATCH --output=logs/c2c_photos_%j.out
#SBATCH --error=logs/c2c_photos_%j.err
#SBATCH --time=36:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=batch
#
# Download all Camptocamp outing photos (MI thumbs, ~204k / ~9.6 GB).
# Resumes from existing catalog + on-disk files. Rebuilds training_samples at end.
#
# Review, then from repo root:
#   sbatch tools/sbatch_download_c2c_photos.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs data/raw/camptocamp/photos/MI
source tools/env.sh

# 0 = unlimited photos and all images per outing
PYTHONUNBUFFERED=1 .venv/bin/trail-hazard-map ingest-photos \
  --size MI \
  --max-photos 0 \
  --max-photos-per-outing 0 \
  --assemble

echo "Done. Catalog: data/processed/camptocamp_outing_photos.parquet"
du -sh data/raw/camptocamp/photos/MI || true
