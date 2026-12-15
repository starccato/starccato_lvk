#!/bin/bash
#SBATCH --job-name=star-rank
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --tmp=2G
set -euo pipefail
cd "${STAR_PACKAGE:?}"
source ./env.sh
shared="$STAR_RUN"
cases=$("$STAR_PY" ./production.py cases "$shared" "${SLURM_ARRAY_TASK_ID:?}")
mapfile -t cases <<< "$cases"
test "${#cases[@]}" -eq 3
failed=0
keep_failure() {
    local archive
    archive=$(mktemp "$shared/failed-${case}-${SLURM_JOB_ID:?}.XXXXXX")
    tar -cf "$archive" -C "$scratch" .
    printf 'Retained failed diagnostics: %s\n' "$archive" >&2
}
for case in "${cases[@]}"; do
    if "$STAR_PY" case_archive.py check --shared "$shared" --case "$case"; then
        printf '%s SKIP verified %s\n' "$(date -u +%FT%TZ)" "$case"
        continue
    else
        rc=$?
        test "$rc" -eq 3 || exit "$rc"
    fi
    scratch=$(mktemp -d "${JOBFS:?Request node-local scratch}/star-$case.XXXXXX")
    cp "$shared/inventory.json" "$shared/config.json" "$shared/launch-ready.json" "$scratch/"
    mkdir "$scratch/results"
    printf '%s CASE START %s\n' "$(date -u +%FT%TZ)" "$case"
    if STAR_RUN="$scratch" "$STAR_PY" -u run.py --mode pilot --case "$case" 2>&1 | tee "$scratch/case.log"; then
        if ! "$STAR_PY" case_archive.py publish --shared "$shared" --scratch "$scratch" --case "$case"; then
            keep_failure
            exit 1
        fi
        printf '%s CASE DONE %s\n' "$(date -u +%FT%TZ)" "$case"
    else
        keep_failure
        printf '%s CASE FAILED %s\n' "$(date -u +%FT%TZ)" "$case" >&2
        failed=1
    fi
done
exit "$failed"
