#!/bin/bash
#SBATCH --job-name=star-local-smoke
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --tmp=2G
set -euo pipefail
cd "${STAR_PACKAGE:?}"
source ./env.sh
: "${STAR_FIXTURE_GROUP:?Choose a historical group in the fixture inventory}"
shared="$STAR_RUN"
# Refuse an existing destination so fixture files cannot mix with a real run.
mkdir "$shared"
"$STAR_PY" -u gate.py --fixture --fixture-group "$STAR_FIXTURE_GROUP" --data "$STAR_DATA" --out "$shared/inventory.json"
mapfile -t cases < <("$STAR_PY" - "$shared/inventory.json" "$STAR_FIXTURE_GROUP" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d['fixture'] and sys.argv[2] in d['groups']
for c in d['cases']:
    if c.startswith(sys.argv[2]+'_'):
        print(c)
PY
)
test "${#cases[@]}" -eq 3
"$STAR_PY" -u run.py --mode preflight --case "${cases[0]}"
"$STAR_PY" - "$shared" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
keys=('inventory.json','config.json')
(p/'launch-ready.json').write_text(json.dumps({k:hashlib.sha256((p/k).read_bytes()).hexdigest() for k in keys}))
PY
for case in "${cases[@]}"; do
    scratch=$(mktemp -d "${JOBFS:?Request node-local scratch}/star-$case.XXXXXX")
    cp "$shared/inventory.json" "$shared/config.json" "$scratch/"
    mkdir "$scratch/results"
    if ! STAR_RUN="$scratch" "$STAR_PY" -u run.py --mode pilot --case "$case" > "$scratch/case.log" 2>&1; then
        cat "$scratch/case.log"
        exit 1
    fi
    "$STAR_PY" case_archive.py publish --shared "$shared" --scratch "$scratch" --case "$case"
    "$STAR_PY" case_archive.py check --shared "$shared" --case "$case"
done
restored="$JOBFS/archive-check-first"
"$STAR_PY" case_archive.py unpack --shared "$shared" --scratch "$restored" --case "${cases[0]}"
diff "$restored/results/${cases[0]}.json" "$(find "$JOBFS" -path "*/star-${cases[0]}.*/results/${cases[0]}.json" -print -quit)"
echo "Packed historical 3-case Linux smoke complete."
