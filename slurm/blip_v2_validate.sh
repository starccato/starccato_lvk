#!/bin/bash
# Phase 1 validation gates for blip-v2 (studies/blip_v2_validation.py).
#
# The fitting factor is the expensive part: N_STARTS=48 Adam restarts x 500
# steps, and each step vmaps a +-25 ms shift grid over the full 4 s segment --
# for THREE decoders (ccsne, the production gengli blip, blip-v2) per target.
# JAX in this venv is CPU-only (`jax.devices() -> [CpuDevice]`), so the only
# lever is threads; --cpus-per-task feeds XLA's CPU thread pool.
#
# Measured: one fitting factor is ~144 s, so ~7.2 min per target for the three
# decoders. Gate 1 is ~90 deduped O3b events/detector (~11 h serially) and gate
# 2 is 60 CCSN targets (~7 h), hence the job array -- each task scores the
# targets where (position % nshards == shard) and writes its own CSV. Merge
# afterwards with --merge, which is what produces the bin table and win counts.
#
# Required submission variables:
#   GATE   real | ccsn
#   IFO    H1 | L1
#
# Optional:
#   RUN (default O3b -- the held-out run; NEVER train on it), MODEL_DIR,
#   N_CCSN, RESULTS_ROOT, VENV
#
# Example (12 shards, ~1 h each):
#   sbatch --array=0-11 --export=ALL,GATE=real,IFO=L1 slurm/blip_v2_validate.sh
#   sbatch --array=0-11 --export=ALL,GATE=ccsn,IFO=L1 slurm/blip_v2_validate.sh
# then, once the array finishes:
#   ./.venv/bin/python studies/blip_v2_validation.py --merge --gate real \
#       --ifo L1 --stratified-dir <dir> --model-dir <dir> \
#       --outdir /fred/oz303/avajpeyi/results/starccato_lvk/blip_v2_validation

#SBATCH --job-name=starccato_blip_v2_val
#SBATCH --account=oz303
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/blipv2val_%j.out
#SBATCH --error=slurm/logs/blipv2val_%j.err

set -euo pipefail

GATE=${GATE:?set GATE to real or ccsn}
IFO=${IFO:?set IFO to H1 or L1}
RUN=${RUN:-O3b}
N_CCSN=${N_CCSN:-60}
REPO_ROOT=${SLURM_SUBMIT_DIR:-$PWD}
VENV=${VENV:-/fred/oz303/avajpeyi/codes/starccato_lvk/.venv}
RESULTS_ROOT=${RESULTS_ROOT:-/fred/oz303/avajpeyi/results/starccato_lvk}
MODEL_DIR=${MODEL_DIR:-/fred/oz303/avajpeyi/codes/starccato_jax/out_blip_v2}

STRAT_DIR=${RESULTS_ROOT}/blip_train_${RUN,,}/${IFO}
OUTDIR=${RESULTS_ROOT}/blip_v2_validation

cd "${REPO_ROOT}"
mkdir -p slurm/logs "${OUTDIR}"

# The venv interpreter links against the module-provided libpython3.11.so, so the
# module MUST be loaded before use.
module load gcc/12.3.0 python/3.11.3

# Progress lines must reach the log as they happen, not at process exit --
# python block-buffers stdout when it is redirected to a file.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export XLA_FLAGS="--xla_force_host_platform_device_count=${SLURM_CPUS_PER_TASK:-1}"
# The evaluation run's strain must be readable if any bundle is still missing.
export STARCCATO_LVK_GWOSC_RUN=${RUN}

"${VENV}/bin/python" studies/blip_v2_validation.py \
  --gate "${GATE}" --ifo "${IFO}" --run "${RUN}" \
  --stratified-dir "${STRAT_DIR}" \
  --model-dir "${MODEL_DIR}" \
  --n-ccsn "${N_CCSN}" \
  --outdir "${OUTDIR}" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" \
  --nshards "${NSHARDS:-$(( ${SLURM_ARRAY_TASK_COUNT:-1} ))}"
