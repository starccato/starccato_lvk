"""Freeze six new catalogue triggers and prepare paired real/noise/injection data.

No score-dependent selection or replacement. Acquisition failures are retained.
The six injections use network SNRs 8,16,32 (two each) and distinct validation
waveforms fixed before evidence evaluation. This is a small calibration pilot.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import h5py
from blip_stratified_sample import load_catalog
from real_noise_io import build_bundle,inject_into_bundle
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data
from snr_vs_odds_roc_coherent import _inject_coherent,per_detector_snr
from starccato_jax.data import TrainValData

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'starccato_lvk/out_frozen_coherence'

def freeze(known_paired=False, allow_time_shifted=True):
    OUT.mkdir(exist_ok=True)
    path=OUT/'cohort.json'
    if path.exists():return json.loads(path.read_text())
    used=set()
    for base in ([ROOT/'v043'] if not known_paired else []) + [p for p in ROOT.glob('local_ppc*') if p.is_dir()]:
        for p in base.glob('*/e*/manifest.json'):
            m=json.loads(p.read_text());g=m.get('gps',{}).get('blip')
            if g is not None:used.add((m.get('glitch_det'),int(g)))
    for p in (ROOT/'blip_stratified').glob('*/sample_manifest.json'):
        ifo=p.parent.name[:2]
        used.update((ifo,int(e['gps'])) for e in json.loads(p.read_text()))
    rng=np.random.default_rng(760013);events=[]
    for host in ['H1','L1']:
        cat=load_catalog(host,'O3b');seen=set();eligible=[]
        for i,r in cat.iterrows():
            key=(host,int(r.event_time))
            if key in used or key in seen:continue
            if known_paired:
                availability=json.loads((ROOT/'starccato_lvk/out_frozen_coherence/data_availability.json').read_text())
                if not all(any(a <= r.event_time-167 and b >= r.event_time+3 for a,b in availability[d]) for d in ['H1','L1']):continue
            seen.add(key);eligible.append(i)
        chosen=rng.choice(eligible,3,replace=False)
        for j,index in enumerate(chosen):
            r=cat.iloc[index]
            events.append({'id':f'{host}_{index}','host':host,'catalog_row':int(index),'gps':float(r.event_time),
                'catalog_snr':float(r.snr),'peak_frequency':float(r.peak_frequency),
                'sky':{'ra':float(rng.uniform(0,2*np.pi)),'dec':float(np.arcsin(rng.uniform(-1,1))),
                       'psi':float(rng.uniform(0,np.pi)),'t_c':0.},
                'target_network_snr':[8.,16.,32.][j], 'ccsn_validation_index':int(rng.integers(0,353))})
    assert len(set(e['ccsn_validation_index'] for e in events))==len(events)
    plan={'seed':760013,'events':events,'noise_offset_seconds':100.,'band':[300.,800.],
          'selection':('uniform catalogue draws conditioned on continuous H1_DATA and L1_DATA availability for both PSD/analysis windows; exclude earlier local pilot and stratified sample; historical campaign scores not consulted, not a blind historical test set' if known_paired else 'uniform catalogue draws, three per host, exclude previous campaign/local-pilot/stratified-development GPS seconds; no score-based replacement'),
          'classes':['real_glitch','noise','inj_ccsn'],'source_h_cross':0,'known_sky':True,'integrate_psi':True,
          'weights':{'noise':.5,'blip':.25,'independent_ccsn':.25},
          'scope':'18-trigger local calibration pilot; six noise windows cannot measure rare false-alarm rates',
          'catalog_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'starccato_lvk/src/starccato_lvk/acquisition/io/data').glob('*_O3b.csv')}}
    if known_paired:
        availability_path=ROOT/'starccato_lvk/out_frozen_coherence/data_availability.json'
        plan['availability_sha256']=hashlib.sha256(availability_path.read_bytes()).hexdigest()
        plan['first_draw_retained_at']=str(ROOT/'starccato_lvk/out_frozen_coherence')
    elif allow_time_shifted:
        from shifted_detector_background import plan_sources
        availability_path=ROOT/'starccato_lvk/out_frozen_coherence/data_availability.json'
        availability=json.loads(availability_path.read_text())
        for event in events:
            event['data_sources']=plan_sources(event,availability)
        plan['pairing']='synthetic detector pairs; keep host blip GPS, choose nearest available other windows before inference; no coincident-data requirement'
        plan['availability_sha256_for_donors']=hashlib.sha256(availability_path.read_bytes()).hexdigest()
        plan['selection']+='; missing counterpart/background data use recorded time-shifted donors'
    path.write_text(json.dumps(plan,indent=2));return plan

def prepare(plan,only=None):
    data=TrainValData.load(source='ccsne',seed=0);status=[]
    for event in plan['events']:
        if only and event['id']!=only:continue
        out=OUT/'data'/event['id'];out.mkdir(parents=True,exist_ok=True)
        try:
            bundles={}
            full_by_detector={}
            if 'availability_sha256' in plan:
                from gwpy.timeseries import TimeSeries
                for det in ['H1','L1']:
                    raw=out/f'raw_{det}.hdf5'
                    if raw.exists():full=TimeSeries.read(raw,format='hdf5',path='strain')
                    else:
                        print('FETCH FULL',event['id'],det,flush=True)
                        full=TimeSeries.fetch_open_data(det,event['gps']-167,event['gps']+3,cache=True,timeout=60)
                        full.write(raw,format='hdf5',path='strain')
                    full_by_detector[det]=full
            if 'data_sources' in event:
                from shifted_detector_background import prepare_sources
                bundles=prepare_sources(event,out)
            for category,offset,sub in ([] if bundles else [('real_glitch',0,'realg'),('noise',100,'noise')]):
                bundles[category]={}
                for det in ['H1','L1']:
                    print('FETCH',event['id'],category,det,flush=True)
                    if det in full_by_detector:
                        from starccato_lvk.acquisition.io.strain_loader import strain_loader
                        destination=out/sub/det
                        if not list(destination.glob('analysis_bundle_*.hdf5')):
                            strain_loader(event['gps']-offset,outdir=str(destination),detector=det,require_cat3=False,
                                data_fetcher=lambda a,b,full=full_by_detector[det]:full.crop(a,b))
                        bundles[category][det]=str(next(destination.glob('analysis_bundle_*.hdf5')).resolve())
                    else:
                        bundles[category][det]=str(build_bundle(event['gps']-offset,out/sub/det,det).resolve())
            prep=prepare_multi_detector_data(['H1','L1'],bundle_paths=bundles['noise'],flow=300,fmax=800)
            # Match the host-centred coherent arrival prior used in recovery.
            host=next(d for d in prep.detectors if d.name==event['host'])
            sky={**event['sky'],'t_c':-float(host.delay_from_geocenter(event['sky']['ra'],event['sky']['dec'],prep.gmst))}
            n=len(prep.window);dt=1/4096.
            injection,achieved=_inject_coherent(prep,event['target_network_snr'],n,dt,300,800,
                np.asarray(data.val[event['ccsn_validation_index']]),sky=sky)
            assert abs(achieved-event['target_network_snr'])<1e-5
            bundles['inj_ccsn']={d:str(inject_into_bundle(Path(bundles['noise'][d]),injection[d],out/'ccsn'/f'{d}.hdf5').resolve()) for d in ['H1','L1']}
            manifest={'schema_version':3,'sky':event['sky'],'glitch_det':event['host'],'index':event['catalog_row'],
                      'gps':{'blip':event['gps'],'noise':event['gps']-100},'bundles':bundles,
                      'snr':{'inj_ccsn':achieved},'snr_by_detector':{'inj_ccsn':per_detector_snr(prep,injection,n,dt,300,800)},
                      'injection':{'validation_index':event['ccsn_validation_index'],'source_cross_zero':True,'sky':sky},
                      'bundle_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for b in bundles.values() for p in b.values()}}
            if 'data_sources' in event:
                manifest['data_sources']=event['data_sources']
                manifest['pairing']=plan['pairing']
                manifest['response_epoch']='synthetic analysis GPS; common sky/GMST for injection and recovery, independent of donor acquisition times'
            (out/'manifest.json').write_text(json.dumps(manifest,indent=2));status.append({'event':event['id'],'prepared':True})
        except Exception as exc:
            status.append({'event':event['id'],'prepared':False,'error':repr(exc),'cause':repr(exc.__cause__)})
            print('PREP FAILED',status[-1],flush=True)
        (OUT/'preparation_status.json').write_text(json.dumps(status,indent=2))
    return status

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze-only',action='store_true');p.add_argument('--only')
    p.add_argument('--known-paired',action='store_true');p.add_argument('--outdir',type=Path)
    p.add_argument('--require-coincident',action='store_true',help='Disable synthetic donor pairing for a new cohort; existing frozen cohorts retain their policy')
    a=p.parse_args()
    if a.outdir:OUT=a.outdir.resolve()
    plan=freeze(a.known_paired,not a.require_coincident);print(json.dumps(plan,indent=2),flush=True)
    if not a.freeze_only:prepare(plan,a.only)
