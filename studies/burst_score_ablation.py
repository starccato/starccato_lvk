"""Decompose saved evidence rankings; no retraining, sampler calls or tuned cuts.

Exploratory analysis of the frozen development cohort. All evidence terms are
noise-relative. Compute nonlinear ratios per repeat before averaging, as in the
original campaign. Paired bootstrap resamples complete event groups.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score, roc_curve

CLASSES = ('real_glitch', 'noise', 'inj_ccsn')
NAMES = {
 'snr': 'Recovered coherent SNR',
 'coherence_fraction': 'Coherent / independent fitted power',
 'coherence_llr': 'Maximized coherent-minus-independent log likelihood',
 'logB_SN': 'Signal / noise evidence',
 'logB_CI': 'Coherent / independent CCSN evidence',
 'logB_CGN': 'Signal / per-detector blip-noise mixture',
 'logB_CIN': 'Signal / per-detector independent-CCSN-noise mixture',
 'lnBCR': 'Signal / extended incoherent mixture',
}


def evidence_scores(z):
    b=np.array([z['glitch_'+d] for d in ('h1','l1')])
    c=np.array([z['independent_ccsn_'+d] for d in ('h1','l1')])
    return dict(logB_SN=z['signal'], logB_CI=z['signal']-c.sum(),
        logB_CGN=z['signal']-np.logaddexp(np.log(.5),np.log(.5)+b).sum(),
        logB_CIN=z['signal']-np.logaddexp(np.log(.5),np.log(.5)+c).sum(),
        lnBCR=z['signal']-logsumexp(np.stack([np.full(2,np.log(.5)),np.log(.25)+b,np.log(.25)+c]),axis=0).sum())


def paired_auc(negative,positive,counts):
    matrix=(positive[:,None]>negative[None,:]).astype(float)+.5*(positive[:,None]==negative[None,:])
    boot=np.einsum('bi,bi->b',counts@matrix,counts)/len(positive)**2
    return float(matrix.mean()),boot


def main(inputs,out,repeats):
    out.mkdir(parents=True,exist_ok=True)
    files=[inputs/'followup_term_summary.json',inputs/'coherent_snr_results.json']
    rows=json.loads(files[0].read_text());snrs=json.loads(files[1].read_text())
    models=sorted({r['model'] for r in rows})
    n=len({r['event'] for r in rows})
    assert n>=10 and len(rows)==len(models)*3*n and len(snrs)==3*n
    lookup={(r['event'],r['category']):r for r in snrs};assert len(lookup)==3*n
    records=[];single=[]
    for r in rows:
        assert all(len(v)==2 for v in r['terms'].values())
        z=[{k:v[i]['logZ'] for k,v in r['terms'].items()} for i in (0,1)]
        scores=[evidence_scores(v) for v in z]
        averages={k:float(np.mean([s[k] for s in scores])) for k in scores[0]}
        assert abs(averages['lnBCR']-r['lnBCR'])<1e-8
        s=lookup[(r['event'],r['category'])];rho2=s['coherent_snr']**2;ind2=s['incoherent_subspace_snr']**2
        assert rho2<=ind2+1e-5*max(1,ind2)
        records.append(dict(event=r['event'],host=r['host'],model=r['model'],category=r['category'],**averages,
            snr=np.sqrt(rho2),coherence_fraction=rho2/max(ind2,1e-300),coherence_llr=.5*(rho2-ind2)))
        for d in ('h1','l1'):
            if r['category']=='real_glitch' and d.upper()!=r['host']:continue
            single.append(dict(event=r['event'],host=r['host'],model=r['model'],category=r['category'],detector=d.upper(),
                snr=s.get('single_detector_snr',{}).get(d.upper(),np.nan),
                logB_SN=float(np.mean([v['independent_ccsn_'+d] for v in z])),
                logB_SGN=float(np.mean([v['independent_ccsn_'+d]-np.logaddexp(np.log(.5),np.log(.5)+v['glitch_'+d]) for v in z]))))
    frame=pd.DataFrame(records);frame.to_csv(out/'scores.csv',index=False)
    pd.DataFrame(single).to_csv(out/'single_detector_scores.csv',index=False)
    ids=sorted(frame.event.unique())
    rng=np.random.default_rng(2026091407);draws=rng.integers(0,n,(repeats,n))
    counts=np.array([np.bincount(d,minlength=len(ids)) for d in draws])
    scope='Existing development cohort; exploratory score decomposition. No FAR or cWB comparison.'
    if (inputs/'status.json').exists():
        scope=json.loads((inputs/'status.json').read_text()).get('scope',scope)+' No FAR or cWB comparison.'
    summary=dict(scope=scope,groups=n,classes=list(CLASSES),
      definitions=NAMES,bootstrap=dict(repeats=repeats,seed=2026091407,unit='whole event group',limitations='Conditional on this examined catalogue; waveform-family correlation is not modeled'),
      input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},curves={},paired_differences={})
    metrics=[]
    for model in models:
        sub=frame[frame.model==model]
        arrays={k:sub.pivot(index='event',columns='category',values=k).loc[ids,list(CLASSES)].to_numpy() for k in NAMES}
        for ni,negative in enumerate(CLASSES[:2]):
            boot={}
            for k,arr in arrays.items():
                neg,pos=arr[:,ni],arr[:,2];auc,b=paired_auc(neg,pos,counts);boot[k]=b
                assert abs(auc-roc_auc_score(np.r_[np.zeros(n),np.ones(n)],np.r_[neg,pos]))<1e-12
                f,t,cut=roc_curve(np.r_[np.zeros(n),np.ones(n)],np.r_[neg,pos],drop_intermediate=False)
                ci=np.quantile(b,[.025,.975]);threshold=np.sort(neg)[::-1][min(int(np.floor(.1*n)),n-1)]
                result=dict(model=model,negative=negative,statistic=k,auc=auc,ci95=ci.tolist(),
                    empirical_threshold_strict_gt=float(threshold),false_positives=int(np.sum(neg>threshold)),true_positives=int(np.sum(pos>threshold)),negatives=n,positives=n,
                    target_background_fraction=.1,threshold_scope='Evaluated on the same data, descriptive only; not externally calibrated')
                metrics.append(result);summary['curves'][f'{model}_{negative}_{k}']=result
                pd.DataFrame(dict(fpr=f,tpr=t,threshold=cut)).to_csv(out/f'roc_{model}_{negative}_{k}.csv',index=False)
            for a,b in [('lnBCR','logB_SN'),('lnBCR','coherence_llr'),('lnBCR','logB_CI'),('logB_CGN','lnBCR')]:
                delta=boot[a]-boot[b]
                summary['paired_differences'][f'{model}_{negative}_{a}_minus_{b}']=dict(mean=float(np.mean(delta)),ci95=np.quantile(delta,[.025,.975]).tolist())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    table=pd.DataFrame(metrics);table.to_csv(out/'metrics.csv',index=False)
    lines=['# Saved-score ablation: what contributes to ranking?','',summary['scope'].rstrip('.')+'.','',
      f'All {len(rows)} archived model/case scores reproduce exactly when nonlinear evidence mixtures are formed within each sampler repeat before averaging.','',
      '| Statistic | '+' | '.join(f'{m.upper()}: signal/{label} AUC' for m in models for label in ['blip','background'])+' |',
      '|---|'+'---:|'*(2*len(models))]
    for k in NAMES:
        vals=[summary['curves'][f'{m}_{negative}_{k}']['auc'] for m in models for negative in CLASSES[:2]]
        lines.append('| '+NAMES[k]+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    lines += ['', 'The first three statistics use the PCA-subspace baseline. Where multiple model columns are present, these share the same baseline calculation.', '',
      'The blip evidence uses the frozen PCA model. Stored logZ values are already relative to the Gaussian/noise-scale reference; logB_SN is not an absolute data evidence.', '',
      'The raw coherent-versus-independent maximized likelihood is a simple same-subspace diagnostic. The signal mean is a free coefficient in the nine-column SNR subspace, unlike the probabilistic model. Its nuisance/noise treatment also differs; this comparison does not isolate marginalization alone.', '',
      'The independent-CCSN alternative and explicit blip alternative play different roles. Every mixture weight here was an existing predeclared value; this ablation does not optimize weights or establish which alternative generalizes best.', '',
      'Catalogue blips and injections have different loudness distributions. The large signal/blip gain is evidence of useful discrimination in this sample, not a controlled fixed-SNR or universal burst-search result.', '',
      'Single-detector evidence scores are exported for detector-local morphology comparisons. They retain the saved independent-CCSN amplitude priors and are not a new one-detector physical-source inference run.', '',
      'Paired uncertainty intervals, empirical operating points and machine-readable ROC curves are in summary.json and metrics.csv. AUC intervals are pointwise/exploratory; no correction for the multiple ablations was applied.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(table.pivot(index='statistic',columns=['model','negative'],values='auc').round(4).to_string())
    print(json.dumps(summary['paired_differences'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path('out_roc_100/cluster_results'));p.add_argument('--outdir',type=Path,default=Path('out_burst_score_ablation'));p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args();main(a.inputs,a.outdir,a.bootstrap)
