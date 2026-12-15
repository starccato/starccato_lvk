"""Freeze screened, fully specified rows from a reviewed candidate JSON list."""
import argparse
import hashlib
import json
from pathlib import Path
import random

p=argparse.ArgumentParser()
p.add_argument('candidates',type=Path)
p.add_argument('out',type=Path)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--template',type=Path,default=Path(__file__).with_name('protocol-template.json'))
a=p.parse_args()
rows=json.loads(a.candidates.read_text())
assert len(rows)>=1000 and len({r['id'] for r in rows})==len(rows)
rows.sort(key=lambda r:r['id'])
events=random.Random(a.seed).sample(rows,1000)
for r in events:
    assert r['host'] in ('H1','L1') and r['id']==f"{r['host']}_{int(r['catalog_row'])}"
    assert all(k in r['sky'] for k in ('ra','dec','psi'))
    assert 'arrival_offset_seconds' in r and r['target_network_snr']>0 and r['ccsn_validation_index']>=0
    for cat in ('noise','real_glitch'):
        t=r['gps']-(100 if cat=='noise' else 0)
        assert set(r['data_sources'][cat])=={'H1','L1'}
        assert all(s['analysis_gps']==t for s in r['data_sources'][cat].values())
    assert r['data_sources']['real_glitch'][r['host']]['source_gps']==r['gps']
a.out.parent.mkdir(parents=True,exist_ok=True)
assert not (a.out.parent/'data').exists(), 'Freeze into a new root without cached raw sources'
d=json.loads(a.template.read_text())
d.update(events=events,seed=a.seed,counts={k:1000 for k in d['classes']},
    candidate_rows_sha256=hashlib.sha256(a.candidates.read_bytes()).hexdigest(),
    selection='Deterministic uniform draw from pre-screened independently audited rows; no evidence-based selection.')
with a.out.open('x') as f:
    json.dump(d,f,indent=2,allow_nan=False)
    f.write('\n')

with a.out.with_suffix('.sha256').open('x') as f:
    f.write(hashlib.sha256(a.out.read_bytes()).hexdigest()+'\n')
