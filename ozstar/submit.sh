#!/usr/bin/env bash
# Submit exactly one historical three-case smoke allocation, never production.
set -euo pipefail
usage() { echo "Usage: bash submit.sh [--check]"; }
case "${1:-}" in "") check=0;; --check) check=1;; -h|--help) usage; exit 0;; *) usage >&2; exit 2;; esac
test "$#" -le 1 || { usage >&2; exit 2; }
export STAR_PACKAGE="$(cd "$(dirname "$0")" && pwd)"
export STAR_REPO="$(git -C "$STAR_PACKAGE" rev-parse --show-toplevel)"
project=${STAR_PROJECT:?Set STAR_PROJECT to your writable OzSTAR project work directory}
[[ "$project" = /* && -d "$project" ]] || { echo "STAR_PROJECT must be an existing absolute directory" >&2; exit 2; }
export STAR_ASSETS="${STAR_ASSETS:-$project/smoke-assets}"
export STAR_DATA="${STAR_DATA:-$STAR_ASSETS/data}"
export STAR_PY="${STAR_PY:-$project/.venv/bin/python}"
export STAR_FIXTURE_GROUP="${STAR_FIXTURE_GROUP:-H1_403}"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
[[ "$STAR_PY" = /* && -x "$STAR_PY" ]] || { echo "Set STAR_PY to the absolute Python path in the qualified Linux environment." >&2; exit 2; }
export STAR_RUN="${STAR_RUN:-$project/runs/smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
[[ "$STAR_RUN" = /* && ! -e "$STAR_RUN" ]] || { echo 'STAR_RUN must be a fresh absolute path.' >&2; exit 2; }
git -C "$STAR_REPO" diff --quiet e562e2ac3a15acd31083c45f5773c8c4d5327ea2 -- src studies
"$STAR_PY" - "$STAR_PACKAGE/qualification.json" <<'PY'
from pathlib import Path
from importlib import metadata as md
import hashlib,json,os,sys
q=json.load(open(sys.argv[1]))
a=Path(os.environ['STAR_ASSETS'])
data=Path(os.environ['STAR_DATA'])
def check(p,h):
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h: raise SystemExit(f'Hash mismatch: {p}')
check(data.parent/'cohort.json',q['cohort'])
for n,h in q['priors'].items(): check(a/'priors'/n,h)
for family,n in [('blip','blip-vae5-seed0.h5'),('ccsne','ccsne-vae-seed1.h5')]:
    check(a/'models'/f'{family}-vae'/'model.h5',q['priors'][n])
group=data/os.environ['STAR_FIXTURE_GROUP']
for p in [group/'manifest.json']+[group/c/f'{d}.hdf5' for c in ('realg','noise','ccsn') for d in ('H1','L1')]:
    if not p.is_file(): raise SystemExit(f'Missing fixture file: {p}')
for key,version in (q['versions']|{'starccato-jax':'0.5.0'}).items():
    try: installed=md.version(key)
    except md.PackageNotFoundError: installed='missing'
    if installed!=version: raise SystemExit(f'{key} is {installed}; expected {version}')
print('Inputs and pinned package versions checked. Scientific checks run on the compute node.')
PY
if ((check)); then exit 0; fi
mkdir -p "$project/logs" "$(dirname "$STAR_RUN")"
job=$(sbatch --parsable --export=ALL --account="${STAR_ACCOUNT:-oz303}" --output="$project/logs/smoke-%j.log" "$STAR_PACKAGE/smoke-packed.sbatch")
printf 'Submitted smoke job %s\nRun: %s\nLog: %s\n' "$job" "$STAR_RUN" "$project/logs/smoke-${job%%;*}.log"
