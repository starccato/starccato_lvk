"""Prepare one previously frozen prospective matched group with pinned ROC code."""
import hashlib, json, os, sys
from pathlib import Path
import roc_campaign as rc

root=Path(os.environ['STAR_DATA']).resolve().parent
index=int(sys.argv[1]); raw=(root/'cohort.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==(root/'cohort.sha256').read_text().strip(), 'Frozen cohort changed; stale raw cache must not be reused'
plan=json.loads(raw)
assert len(plan['events'])==1000 and 0<=index<1000
assert plan['band']==[300,800] and plan['roll_off']==.4
rc.ROOT=root
rc.OUT=root
rc.prepare(index)
