"""Prefetch the later frozen intervals while serial preparation handles the first two."""
import concurrent.futures
import json
from pathlib import Path
from gwpy.timeseries import TimeSeries

root=Path('out_frozen_paired_coherence').resolve()
cohort=json.loads((root/'cohort.json').read_text())

def fetch(pair):
    e,d=pair;out=root/'data'/e['id'];out.mkdir(parents=True,exist_ok=True)
    raw=out/f'raw_{d}.hdf5'
    if raw.exists():return {'event':e['id'],'detector':d,'cached':True}
    print('PREFETCH',e['id'],d,flush=True)
    try:
        full=TimeSeries.fetch_open_data(d,e['gps']-167,e['gps']+3,cache=True,timeout=60)
        temporary=out/f'prefetch_{d}.hdf5'
        full.write(temporary,format='hdf5',path='strain',overwrite=True)
        if raw.exists():temporary.unlink()
        else:temporary.replace(raw)
        return {'event':e['id'],'detector':d,'cached':True}
    except Exception as exc:return {'event':e['id'],'detector':d,'cached':False,'error':repr(exc)}

rows=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    jobs=[pool.submit(fetch,(e,d)) for e in cohort['events'][2:] for d in ['H1','L1']]
    for done in concurrent.futures.as_completed(jobs):
        row=done.result();rows.append(row);print('PREFETCH DONE',row,flush=True)
        (root/'prefetch_status.json').write_text(json.dumps(rows,indent=2))
