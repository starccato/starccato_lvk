"""One bounded confirmation cohort for the evidence-ranking paper.

No new surrogate training, cWB or model search. New acquisition episodes and
waveform rows not injected in roc100; same previously examined waveform catalogue
and same frozen models. This is background/row confirmation, not family holdout.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import roc_campaign as rc

OUT = rc.REPO/'out_burst_confirmation'


def freeze():
    path=OUT/'cohort.json'
    if path.exists():return
    old=json.loads((rc.OUT/'cohort.json').read_text())
    from blip_stratified_sample import load_catalog, DATA_DIR
    rng=np.random.default_rng(2026091408)
    forbidden={d:[] for d in ('H1','L1')}
    for d,gps in old['excluded_gps']:forbidden[d].append(gps)
    for e in old['events']:
        for choices in e['data_sources'].values():
            for d,spec in choices.items():forbidden[d].append(spec['source_gps'])
    waves=rng.choice(sorted(set(range(353))-{e['ccsn_validation_index'] for e in old['events']}),100,replace=False)
    events=[]
    for host in ('H1','L1'):
        cat=load_catalog(host,'O3b');n=0
        for index in rng.permutation(len(cat)):
            row=cat.iloc[index];gps=float(row.event_time)
            if any(abs(gps-t)<70 for t in forbidden[host]):continue
            forbidden[host].append(gps)
            events.append(dict(id=f'{host}_{index}',host=host,catalog_row=int(index),gps=gps,
                catalog_snr=float(row.snr),peak_frequency=float(row.peak_frequency),
                target_network_snr=float([4,6,8,12,16][n%5]),ccsn_validation_index=int(waves[len(events)]),
                arrival_offset_seconds=float(rng.uniform(-.01,.01)),
                sky=dict(ra=float(rng.uniform(0,2*np.pi)),dec=float(np.arcsin(rng.uniform(-1,1))),psi=float(rng.uniform(0,np.pi)),t_c=0.)))
            n+=1
            if n==50:break
        assert n==50
    availability_path=rc.REPO/'out_frozen_coherence/data_availability.json'
    availability=json.loads(availability_path.read_text())
    for e in events:
        e['data_sources']={}
        for category,offset in [('real_glitch',0),('noise',100)]:
            e['data_sources'][category]={}
            for d in ('H1','L1'):
                target=e['gps']-offset
                source=target if category=='real_glitch' and d==e['host'] else rc.donor(target,availability[d],forbidden[d])
                if not(category=='real_glitch' and d==e['host']):forbidden[d].append(source)
                e['data_sources'][category][d]=dict(source_gps=source,analysis_gps=target,source_minus_analysis_seconds=source-target,shifted=source!=target)
    plan={**old,'seed':2026091408,'events':events,'counts':{c:100 for c in old['classes']},
        'primary_model':'pca','reference_group_indices':[0,4,50,54],
        'selection':'New random catalogue order, exclude every recorded roc100 source epoch and prior exclusions by 70 seconds; no score cuts or replacements',
        'waveform_scope':'100 distinct validation rows not injected in roc100. Same previously examined catalogue; not blind waveform-family generalization.',
        'confirmation_parent_sha256':rc.sha(rc.OUT/'cohort.json'),
        'scientific_questions':['Signal/noise evidence versus coherent/incoherent evidence versus explicit-glitch mixture','Single-detector morphology versus two-detector coherence','Numerical repeatability and practical cost'],
        'fixed_statistics':['recovered_snr','coherence_llr','logB_SN','logB_CI','logB_CGN','lnBCR'],
        'primary_reporting':'Separate signal-versus-real-blip and signal-versus-off-trigger-background empirical ROC; paired group uncertainty; 10% background acceptance descriptive, no FAR',
        'expansion_policy':'One 100-group PCA confirmation. VAE uses existing comparative results only. No new model training or automatic larger campaign.'}
    plan['catalog_hashes']={d:rc.sha(DATA_DIR/f'{d}_O3b.csv') for d in ('H1','L1')}
    rc.save(path,plan)
    print(json.dumps(dict(groups=100,cases=300,cohort_sha256=rc.sha(path),models=plan['models'],reference_groups=plan['reference_group_indices']),indent=2))


def run(mode,index):
    rc.OUT=OUT
    if mode=='prepare':rc.prepare(index);return
    event=rc.freeze()['events'][index//3]
    if not (OUT/'data'/event['id']/'manifest.json').exists():
        rc.save(OUT/'unavailable'/f'{index}.json',dict(index=index,event=event['id'],reason='No prepared manifest; preserve unavailable case, do not replace'))
        raise RuntimeError('Input acquisition unavailable')
    if mode in ('rank','reference'):
        import roc_rank as rr
        rr.OUT=OUT
        ok=rr.run(index,'pca',base_nlive=1000 if mode=='reference' else 500,base_slices=20 if mode=='reference' else 10,
            analysis_directory=OUT/'reference'/'analysis' if mode=='reference' else None,seed_offset=50000000 if mode=='reference' else 0)
        if not ok:raise RuntimeError('Evidence numerical screen failed')
    else:
        import roc_coherent_snr as snr
        snr.OUT=OUT
        snr.run(index,OUT/'snr')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','prepare','rank','reference','snr','both']);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.mode=='both':
        run('snr',a.index)
        run('rank',a.index)
    elif a.mode=='freeze':freeze()
    else:run(a.mode,a.index)
