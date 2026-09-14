#!/bin/bash
#SBATCH --account=oz303
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --job-name=burst-confirm
set -euo pipefail
module load gcc/12.3.0 python/3.11.3
CAMPAIGN=/fred/oz303/avajpeyi/results/roc100_20260913
CODE="$CAMPAIGN/followup/burst_finish"
cd "$CAMPAIGN/snapshot/starccato_lvk"
export PYTHONPATH="$CODE:$PWD/src:$PWD/../starccato_jax/src:$PWD/studies"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$CAMPAIGN/runtime_cache" MPLCONFIGDIR="${TMPDIR:-/tmp}/burst_${SLURM_JOB_ID}"
PYTHON=/fred/oz303/avajpeyi/codes/starccato_lvk/.venv/bin/python
if [[ "$1" == gate ]]; then
    exec "$PYTHON" "$CODE/burst_confirmation_gate.py" out_burst_confirmation
elif [[ "$1" == summary ]]; then
    exec "$PYTHON" "$CODE/burst_confirmation_summary.py" out_burst_confirmation
else
    exec "$PYTHON" "$CODE/burst_confirmation.py" "$1" --index "$SLURM_ARRAY_TASK_ID"
fi
