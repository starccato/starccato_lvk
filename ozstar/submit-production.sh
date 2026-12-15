#!/usr/bin/env bash
# Explicit two-stage production launch. Never uses the smoke cohort as input.
set -euo pipefail
mode="${1:---help}"
if [[ "$mode" == --help ]]; then
    echo 'Offline: --local-check (data, no seal) | --check (sealed run + data)'
    echo 'SUBMITS with sbatch: --preflight (new run) | --launch (sealed array)'
    exit 0
fi
[[ $# == 1 && "$mode" =~ ^--(local-check|preflight|check|launch)$ ]] || exit 2
STAR_PACKAGE="$(cd "$(dirname "$0")" && pwd)"
STAR_REPO="$(git -C "$STAR_PACKAGE" rev-parse --show-toplevel)"
export STAR_PACKAGE STAR_REPO
: "${STAR_PROJECT:?Set existing STAR_PROJECT}" "${STAR_RUN:?Set an absolute production run directory}"
: "${STAR_DATA:?Set prepared prospective data directory}" "${STAR_EXCLUSIONS:?Set reviewed exclusion audit}"
: "${STAR_EXCLUSIONS_SHA256:?Set independently approved audit digest}" "${STAR_BANK:?Set local seed-0 bank cache}"
export STAR_ASSETS="${STAR_ASSETS:-$STAR_PROJECT/smoke-assets}"
export STAR_PY="${STAR_PY:-$STAR_PROJECT/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
for p in "$STAR_PROJECT" "$STAR_RUN" "$STAR_DATA" "$STAR_EXCLUSIONS" "$STAR_ASSETS" "$STAR_PY" "$STAR_BANK"; do
    [[ "$p" = /* ]] || { echo "Not an absolute path: $p" >&2; exit 2; }
done
[[ -d "$STAR_PROJECT" && -d "$STAR_DATA" && -r "$STAR_EXCLUSIONS" && -x "$STAR_PY" ]]
[[ -s "$(dirname "$STAR_DATA")/cohort.json" && -s "$(dirname "$STAR_DATA")/cohort.sha256" ]]
export STAR_PROJECT STAR_RUN STAR_DATA STAR_EXCLUSIONS STAR_BANK STAR_EXCLUSIONS_SHA256
source "$STAR_PACKAGE/env.sh"
if [[ "$mode" == --preflight ]]; then
    [[ ! -e "$STAR_RUN" && -d "$(dirname "$STAR_RUN")" ]] || exit 2
fi
if [[ "$mode" == --check || "$mode" == --launch ]]; then
    "$STAR_PY" "$STAR_PACKAGE/production.py" check "$STAR_RUN"
fi
"$STAR_PY" "$STAR_PACKAGE/gate.py" --local-check --data "$STAR_DATA" --exclusions "$STAR_EXCLUSIONS"
[[ "$mode" != --local-check ]] || exit 0
if [[ "$mode" != --preflight ]]; then
    "$STAR_PY" "$STAR_PACKAGE/production.py" check "$STAR_RUN"
    [[ "$mode" == --launch ]] || exit 0
    free="${STAR_SHARED_INODES_FREE:?Set STAR_SHARED_INODES_FREE from the latest quota for the run directory group}"
    [[ "$free" =~ ^[1-9][0-9]{0,8}$ ]] && (( free >= 10000 )) ||
        { echo 'Require >=10,000 free shared inodes after staging inputs (about 7,000 outputs, plus reserve).' >&2; exit 2; }
    mkdir "$STAR_RUN/array-submission" || { echo 'This run already has an array submission record; inspect it before retrying.' >&2; exit 2; }
    if sbatch --parsable --export=ALL --account="${STAR_ACCOUNT:-oz303}" \
        --array=0-999%12 --output="$STAR_RUN/rank-%A_%a.log" "$STAR_PACKAGE/rank.sbatch" > "$STAR_RUN/array-submission/jobid"; then
        printf 'Submitted array %s\n' "$(cat "$STAR_RUN/array-submission/jobid")"
    else
        echo 'Submission failed or is uncertain; check squeue before retrying.' >&2
        exit 1
    fi
else
    mkdir "$STAR_RUN"
    sbatch --parsable --export=ALL --account="${STAR_ACCOUNT:-oz303}" \
        --output="$STAR_RUN/preflight-%j.log" "$STAR_PACKAGE/preflight.sbatch"
fi
