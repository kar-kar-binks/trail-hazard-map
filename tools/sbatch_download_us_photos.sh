#!/bin/bash
#SBATCH --job-name=thm-us-photos
#SBATCH --output=logs/us_photos_%j.out
#SBATCH --error=logs/us_photos_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=batch
#
# Download all 24,623 matched US Mapillary JPEGs using the read-enabled token,
# update us_matched_ground_truth_qc_pass, and refresh training_samples.
#
# Review, then submit with:
#   sbatch tools/sbatch_download_us_photos.sh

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

PYTHONUNBUFFERED=1 python - <<'PY'
from pathlib import Path
from trail_hazard_map.data.assemble_training import assemble_training_samples
from trail_hazard_map.data.config_us import PROCESSED
from trail_hazard_map.data.ingest_us_photos import download_us_photos
from trail_hazard_map.data.io_util import read_table, write_table

pq = PROCESSED / "us_matched_ground_truth_qc_pass.parquet"
df = read_table(pq)
print(f"Loaded {len(df)} matched US photos", flush=True)
stats = download_us_photos(df, max_download=len(df), workers=12)
print("Download stats:", stats, flush=True)

df["downloaded"] = df["photo_path"].apply(
    lambda p: bool(p) and Path(str(p)).exists() and Path(str(p)).stat().st_size > 1000
)
write_table(df, pq)
df.to_csv(PROCESSED / "us_matched_ground_truth_qc_pass.csv", index=False)
print(f"Updated downloaded={int(df['downloaded'].sum())}/{len(df)}", flush=True)

rep = assemble_training_samples(force=True)
print("Re-assembled training_samples:", rep, flush=True)
PY

echo "Done."
