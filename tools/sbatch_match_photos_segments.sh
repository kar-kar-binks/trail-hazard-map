#!/bin/bash
#SBATCH --job-name=thm-match-seg
#SBATCH --output=logs/match_photos_segments_%j.out
#SBATCH --error=logs/match_photos_segments_%j.err
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=batch
#
# Rematch all C2C/Mapillary photos to osm_segments_europe (needs large RAM).
# Review, then: sbatch tools/sbatch_match_photos_segments.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
source tools/env.sh
PYTHONUNBUFFERED=1 .venv/bin/trail-hazard-map match-photos-segments --force
