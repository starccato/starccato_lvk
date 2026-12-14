"""Audit prepared data and write an inventory only on a full pass."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import h5py
import numpy as np

CLASSES = {'real_glitch':'realg','noise':'noise','inj_ccsn':'ccsn'}
DETS = ('H1','L1')
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def read(p):
    return json.loads(p.read_text())

def main(a):
    root=a.data.absolute(); plan=root.parent/'cohort.json'; c=read(plan)
    assert set(c['classes'])==set(CLASSES) and c['band']==[300,800] and c['roll_off']==.4
    assert c['weights']=={'noise':.5,'blip':.25,'independent_ccsn':.25}
    events=[e for e in c['events'] if not a.fixture or (root/e['id']/'manifest.json').exists()]
    if a.fixture_group:
        assert a.fixture, 'Single-group audit is for fixture use only'
        events=[e for e in events if e['id']==a.fixture_group]
    assert len(events)==(1 if a.fixture_group else 95 if a.fixture else 1000), f'{len(events)} matching groups'
    assert len(set(e['id'] for e in events))==len(events)
    assert all(e['id']==f"{e['host']}_{int(e['catalog_row'])}" for e in events)
    if not a.fixture:
        assert sha(plan)==plan.with_suffix('.sha256').read_text().strip()
        assert a.exclusions, 'Production needs a frozen overlap/negative-quality audit'
        exc=read(a.exclusions)
        assert exc['cohort_sha256']==sha(plan)
        for m in ('ccsn_train_and_selection','blip_train_and_selection','historical_data'):
            x=exc['sources'][m]
            assert sha(a.exclusions.parent/x['path'])==x['sha256']
        assert exc['held_out_waveform_hashes'] and exc['excluded_gps']
        assert set(exc['verified_noise_and_blip_groups'])=={e['id'] for e in events}
        forbidden={d:[float(x[1]) for x in exc['excluded_gps'] if x[0]==d] for d in DETS}
        for e in events:
            for cat in ('noise','real_glitch'):
                for d in DETS:
                    s=e['data_sources'][cat][d]
                    assert s['analysis_gps']==e['gps']-(100 if cat=='noise' else 0)
                    t=float(s['source_gps'])
                    assert math.isfinite(t) and all(abs(t-b)>=70 for b in forbidden[d]), (e['id'],cat,d,t)
                    forbidden[d].append(t)
    h=sha(plan); inv={'cohort_sha256':h,'fixture':a.fixture,'groups':[],'cases':[],'manifests':{}}
    seen=set()
    for e in events:
        g=e['id']; mpath=root/g/'manifest.json'; m=read(mpath)
        assert m['schema_version']==4 and m['cohort_sha256']==h
        assert m['data_sources']==e['data_sources'] and m['sky']==e['sky']
        assert m['glitch_det']==e['host'] and m['index']==e['catalog_row']
        assert m['injection']['validation_index']==e['ccsn_validation_index']
        if not a.fixture: assert m['injection']['raw_waveform_sha256'] in exc['held_out_waveform_hashes']
        snr=m['snr']['inj_ccsn']; assert abs(snr-e['target_network_snr'])<1e-5
        assert abs(math.hypot(*m['snr_by_detector']['inj_ccsn'].values())-snr)<1e-5
        assert set(m['bundles'])==set(CLASSES)
        assert len(m['bundle_sha256'])==6
        arr={}
        for cat,sub in CLASSES.items():
            assert set(m['bundles'][cat])==set(DETS)
            for det in DETS:
                n=m['bundles'][cat][det]
                assert tuple(Path(n).parts[-3:])==(g,sub,f'{det}.hdf5')
                path=root/g/sub/f'{det}.hdf5'; assert sha(path)==m['bundle_sha256'][n],path
                with h5py.File(path) as f:
                    source=e['data_sources']['noise' if cat=='inj_ccsn' else cat][det]
                    assert abs(f.attrs['trigger_time']-source['analysis_gps'])<1e-4
                    assert abs(f.attrs['source_trigger_time']-source['source_gps'])<1e-4
                    assert Path(f.attrs['source_bundle_path']).name==f'{det}.hdf5'
                    rawhash=f.attrs['source_bundle_sha256']
                    fingerprint=hashlib.sha256(f['full_strain/values'][:].tobytes()).hexdigest()
                    if cat!='inj_ccsn':
                        assert rawhash not in seen and fingerprint not in seen, (g,cat,det)
                        seen.update([rawhash,fingerprint])
                    x=f['strain/values'][:]; psd=f['psd/values'][:]
                    assert x.shape==(16384,) and np.isfinite(x).all()
                    assert psd.ndim==1 and psd.size and np.isfinite(psd).all() and (psd>0).all()
                arr[cat,det]=(x,psd,rawhash,fingerprint)
        for det in DETS:
            x,p,hx,fx=arr['noise',det]; y,q,hy,fy=arr['inj_ccsn',det]
            assert hx==hy and fx==fy
            assert np.array_equal(p,q) and np.any(x!=y)
        inv['groups'].append(g); inv['cases'] += [f'{g}_{cat}' for cat in c['classes']]
        inv['manifests'][g]=sha(mpath)
    assert len(inv['cases'])==len(set(inv['cases']))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():
        assert read(a.out)==inv,'Existing inventory differs; use a fresh run directory'
    else:
        a.out.write_text(json.dumps(inv,indent=2)+'\n')
    print(f"PASS {'fixture only' if a.fixture else 'production'}: {len(events)} groups, {len(inv['cases'])} cases")

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--exclusions',type=Path)
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--fixture-group')
    main(p.parse_args())
