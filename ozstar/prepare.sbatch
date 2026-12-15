#!/bin/bash
#SBATCH --job-name=star-prep
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
set -euo pipefail
cd "${STAR_PACKAGE:?}"
source ./env.sh
exec "$STAR_PY" -u ./prepare.py "${SLURM_ARRAY_TASK_ID:?}"
