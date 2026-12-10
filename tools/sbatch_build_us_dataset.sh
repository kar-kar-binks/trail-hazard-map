#!/bin/bash
#SBATCH --job-name=thm-us-expand
#SBATCH --output=logs/us_expand_%j.out
#SBATCH --error=logs/us_expand_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --partition=batch
#
# Continental U.S. trail-hazard dataset build (13 CONUS mountain AOIs):
#   1. USFS TrailNFS + NPS Public Trails + OSM <=50m segments
#   2. Cleaned NETC + Avalanche.org + CAIC (+ optional NPS Alerts)
#   3. Mapillary tiles + Wikimedia Commons geotagged photos -> segment match & download
#   4. Open-Meteo daily weather join + unified training_samples assembly
#
# Review, then submit with:
#   sbatch tools/sbatch_build_us_dataset.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
source tools/env.sh

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

PYTHONUNBUFFERED=1 .venv/bin/trail-hazard-map build-us \
  --max-photos 25000

echo "Done."
ls -lh data/processed/us_* data/processed/training_samples.* 2>/dev/null || true
