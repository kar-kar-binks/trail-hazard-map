#!/bin/bash
#SBATCH --job-name=thm-gt-valais
#SBATCH --output=logs/build_gt_valais_%j.out
#SBATCH --error=logs/build_gt_valais_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=batch
#
# Rebuild Swiss trail + OSM + Mapillary ground truth for Valais AOI.
# Review this script, then submit with: sbatch tools/sbatch_build_gt_valais.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
source tools/env.sh
export MAPILLARY_ACCESS_TOKEN="${MAPILLARY_ACCESS_TOKEN:-}"
.venv/bin/trail-hazard-map build-gt --force --refetch-raw --no-demo-photos
.venv/bin/trail-hazard-map build-conditions --force --netc-pages 400
