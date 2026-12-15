#!/bin/bash
#SBATCH --job-name=star-gate
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${STAR_PACKAGE:?}"
source ./env.sh
"$STAR_PY" - <<'PYCODE'
from importlib.metadata import version
import json
q=json.load(open("qualification.json"))
for name,expected in (q["versions"] | {"starccato-jax": "0.5.0"}).items():
    if version(name) != expected:
        raise SystemExit(f"{name}: expected {expected}, got {version(name)}")
PYCODE
"$STAR_PY" -u ./gate.py --data "$STAR_DATA" --out "$STAR_RUN/inventory.json" --exclusions "${STAR_EXCLUSIONS:?}"
case=$("$STAR_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cases"][0])' "$STAR_RUN/inventory.json")
"$STAR_PY" -u ./run.py --mode preflight --case "$case"
"$STAR_PY" - "$STAR_RUN" <<'PYCODE'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1]); keys=('inventory.json','config.json')
payload={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in keys}
tmp=root/'launch-ready.tmp'
tmp.write_text(json.dumps(payload))
tmp.replace(root/'launch-ready.json')
PYCODE
