"""Collect the fixed confirmation experiment without hiding incomplete groups."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from burst_score_ablation import main as ablate
from sklearn.metrics import roc_auc_score,roc_curve


def summarize(root):
    plan=json.loads((root/'cohort.json').read_text());out=root/'summary';out.mkdir(exist_ok=True)
    raw=[];snrs=[];coverage=[]
    for e in plan['events']:
        group=[];group_snr=[]
        manifest=root/'data'/e['id']/'manifest.json'
        for c in plan['classes']:
            path=root/'analysis/pca'/f"{e['id']}_{c}.json";sp=root/'snr'/f"{e['id']}_{c}.json"
            r=json.loads(path.read_text()) if path.exists() else {}
            valid=bool(r.get('complete') and r.get('all_term_checks_passed') and sp.exists())
            coverage.append(dict(event=e['id'],host=e['host'],category=c,prepared=manifest.exists(),complete=bool(r.get('complete')),valid=valid,snr_available=sp.exists()))
            if valid:
                seen={}
                for terms in [r.get('original_terms',{}),r['terms']]:
                    for name,pair in terms.items():
                        for a in pair:seen[(name,a['seed'],a['nlive'])]=a
                group.append(dict(event=e['id'],host=e['host'],model='pca',category=c,network_snr=e['target_network_snr'],
                    terms={k:[{name:a[name] for name in ['logZ','error','seed','nlive']} for a in pair] for k,pair in r['terms'].items()},
                    lnBCR=r['extended_lnBCR'],standalone_seconds=sum(a.get('seconds_including_audit',0) for a in seen.values())))
                group_snr.append(json.loads(sp.read_text()))
        if len(group)==3:raw.extend(group);snrs.extend(group_snr)
    cov=pd.DataFrame(coverage);cov.to_csv(out/'case_status.csv',index=False)
    status=dict(planned_groups=len(plan['events']),prepared_groups=int(cov.groupby('event').prepared.all().sum()),
        expected_cases=len(cov),complete_cases=int(cov.complete.sum()),numerically_valid_cases=int(cov.valid.sum()),paired_complete_groups=len(raw)//3,
        excluded_groups=sorted(set(cov.event)-{r['event'] for r in raw}),
        scope=plan['waveform_scope'],selection='ROC conditional on groups with all three valid cases; acquisition/numerical failures retained in case_status.csv',
        reference_gate=json.loads((root/'reference_gate.json').read_text()) if (root/'reference_gate.json').exists() else None)
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps({k:v for k,v in status.items() if k!='reference_gate'},indent=2))
    if len(raw)<30:return
    (out/'followup_term_summary.json').write_text(json.dumps(raw))
    (out/'coherent_snr_results.json').write_text(json.dumps(snrs))
    ablate(out,out/'score_ablation',2000)
    # Detector-local comparisons on the same groups, restricting real blips to
    # their host detector. Scores retain detector-local amplitude priors.
    sf=pd.read_csv(out/'score_ablation/single_detector_scores.csv');single=[]
    ids=sorted(sf.event.unique());rng=np.random.default_rng(2026091409);n=len(ids)
    counts=rng.multinomial(n,np.ones(n)/n,size=2000)
    for d in ('H1','L1'):
        ds=sf[sf.detector==d]
        for negative in ('real_glitch','noise'):
            for key in ('snr','logB_SN','logB_SGN'):
                table=ds.pivot(index='event',columns='category',values=key).reindex(ids)
                positive=table['inj_ccsn'].to_numpy();neg=table[negative].to_numpy();mask=np.isfinite(neg)
                if not mask.any():continue
                assert np.isfinite(positive).all()
                matrix=(positive[:,None]>neg[mask][None,:]).astype(float)+.5*(positive[:,None]==neg[mask][None,:])
                denom=counts.sum(axis=1)*counts[:,mask].sum(axis=1)
                numerator=np.einsum('bi,bi->b',counts@matrix,counts[:,mask])
                boot=numerator[denom>0]/denom[denom>0]
                labels=np.r_[np.zeros(mask.sum()),np.ones(n)];values=np.r_[neg[mask],positive]
                auc=roc_auc_score(labels,values);f,t,thr=roc_curve(labels,values,drop_intermediate=False)
                pd.DataFrame(dict(fpr=f,tpr=t,threshold=thr)).to_csv(out/f'roc_{d}_{negative}_{key}.csv',index=False)
                single.append(dict(detector=d,negative=negative,statistic=key,auc=auc,ci95=np.quantile(boot,[.025,.975]).tolist(),n_signal=n,n_background=int(mask.sum()),valid_bootstrap_draws=len(boot)))
    (out/'single_detector_metrics.json').write_text(json.dumps(single,indent=2)+'\n')
    timing=[r['standalone_seconds'] for r in raw]
    (out/'timing.json').write_text(json.dumps(dict(median_recorded_seconds=float(np.median(timing)),p90_recorded_seconds=float(np.quantile(timing,.9)),
        includes='Successful timed evidence attempts including saved original/refined runs and projection audits',excludes='Data acquisition, process imports, SNR baseline, queue time and failures without timing records'),indent=2)+'\n')
    report=['# Frozen confirmation results','',f"{status['paired_complete_groups']}/{status['planned_groups']} complete paired groups; {status['numerically_valid_cases']}/{status['expected_cases']} numerically valid cases.",'',
        plan['waveform_scope'], '', 'This is a prespecified confirmation on new data episodes and injection rows with unchanged models. It does not establish waveform-family generalization or an operational FAR.', '',
        'Network statistics and paired uncertainty: score_ablation/report.md and score_ablation/summary.json. Single-detector results: single_detector_metrics.json. Numerical reference: ../reference_gate.json. Missing groups and all case coverage: case_status.csv.', '',
        'Interpret the signal/noise evidence, coherent/incoherent evidence and explicit-glitch mixtures separately. A high signal/noise Bayes factor alone is not evidence against a transient-glitch explanation. Do not select the best statistic after viewing confirmation outcomes and call it a preregistered winner.']
    (out/'report.md').write_text('\n'.join(report)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);summarize(p.parse_args().root)
