: "${STAR_REPO:?Set local starccato_lvk checkout}" "${STAR_PY:?Set Python executable}" "${STAR_DATA:?Set prepared data directory}" "${STAR_RUN:?Set isolated results directory}"
export PYTHONPATH="$STAR_REPO/src:$STAR_REPO/studies"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
git -C "$STAR_REPO" diff --quiet e562e2ac3a15acd31083c45f5773c8c4d5327ea2 -- src studies
