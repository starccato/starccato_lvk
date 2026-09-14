#!/bin/bash
#SBATCH --job-name=bw-roc-pilot
#SBATCH --account=oz303
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=12:00:00
set -euo pipefail
ROOT=/fred/oz303/avajpeyi/results/roc100_20260913/bayeswave_pilot
export PATH=/fred/oz980/avajpeyi/envs/bayeswave/bin:$PATH
export PYTHONPATH="$ROOT/code"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT/cache/${SLURM_JOB_ID}"
export XDG_CACHE_HOME="$ROOT/cache/${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
ulimit -s unlimited
ulimit -c 0
cd "$ROOT"
exec srun python "$ROOT/code/bayeswave_roc_pilot.py" run --root "$ROOT" --task "${SLURM_ARRAY_TASK_ID:-0}" "$@"
