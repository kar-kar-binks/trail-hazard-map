#!/bin/bash
#SBATCH --job-name=thm-expand-cond
#SBATCH --output=logs/expand_conditions_%j.out
#SBATCH --error=logs/expand_conditions_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --partition=batch
#
# Expands Camptocamp (CH/FR/IT/ES/SI/...) + NETC + weather + unified training table.
# Review, then: sbatch tools/sbatch_expand_conditions.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
source tools/env.sh
.venv/bin/trail-hazard-map build-conditions --force --netc-pages 400
