#!/bin/bash
# Submit from the immutable snapshot's starccato_lvk directory.
# MODE=prepare: one event group. MODE=rank: one class, both models.
#SBATCH --account=oz303
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=roc100
set -euo pipefail
module load gcc/12.3.0 python/3.11.3
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src:$PWD/../starccato_jax/src:$PWD/studies"
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/../runtime_cache" UV_CACHE_DIR="$PWD/../runtime_cache/uv"
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/roc_mpl_${SLURM_JOB_ID}"
PYTHON=/fred/oz303/avajpeyi/codes/starccato_lvk/.venv/bin/python
if [[ "${MODE}" == prepare ]]; then
    "$PYTHON" studies/roc_campaign.py prepare --index "${SLURM_ARRAY_TASK_ID}"
else
    "$PYTHON" studies/roc_rank.py --model pca --index "${SLURM_ARRAY_TASK_ID}"
    "$PYTHON" studies/roc_rank.py --model vae --index "${SLURM_ARRAY_TASK_ID}"
fi
