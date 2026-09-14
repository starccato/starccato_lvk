"""Summarize coverage and paired ROC uncertainty without discarding failures silently."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from roc_campaign import OUT, CLASSES, save


def summarize(out, bootstrap=2000):
    plan=json.loads((out/'cohort.json').read_text()); rows=[]; prepared=failed=0
    for e in plan['events']:
        data=out/'data'/e['id']
        prepared += int((data/'manifest.json').exists())
        status=data/'preparation_status.json'
        failed += int(status.exists() and not json.loads(status.read_text()).get('prepared',False))
        for model in ['pca','vae']:
            for category in CLASSES:
                p=out/'analysis'/model/f"{e['id']}_{category}.json"
                r=json.loads(p.read_text()) if p.exists() else {}
                rows.append(dict(event=e['id'],host=e['host'],model=model,category=category,
                    snr=e['target_network_snr'],complete=bool(r.get('complete',False)),
                    valid=bool(r.get('all_term_checks_passed',False)),lnBCR=r.get('extended_lnBCR',np.nan),
                    seconds=sum(x.get('seconds_including_audit',0) for pair in r.get('terms',{}).values() for x in pair),
                    refined_terms=sum(r.get('terms',{}).get(t)!=p for t,p in r.get('original_terms',{}).items())))
    frame=pd.DataFrame(rows); frame.to_csv(out/'case_status.csv',index=False)
    status=dict(groups=len(plan['events']),prepared_groups=prepared,failed_preparation_groups=failed,
                pending_preparation_groups=len(plan['events'])-prepared-failed,
                models={model:dict(expected=300,complete=int(g.complete.sum()),valid=int(g.valid.sum()),
                    failed=int((g.complete & ~g.valid).sum()),pending=int((~g.complete).sum()))
                    for model,g in frame.groupby('model')})
    save(out/'status.json',status)
    # Comparison membership is identical for both models and all three classes.
    groups=frame.groupby('event').valid.all()
    complete_ids=groups[groups].index.to_numpy()
    result=dict(status=status,paired_complete_groups=len(complete_ids),excluded_groups=groups[~groups].index.tolist(),
                interpretation='Conditional on paired complete groups passing numerical checks; report missing/failure coverage separately',
                bootstrap_unit='whole event group including both models and all three classes',curves={})
    if len(complete_ids) < 10:
        result['roc_status']='Waiting for at least 10 complete groups; no inferential ROC from the smoke test.'
        save(out/'roc_summary.json',result); print(json.dumps(status,indent=2)); return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scores={m:np.asarray([[float(frame[(frame.event==e)&(frame.model==m)&(frame.category==c)].lnBCR.iloc[0])
                          for c in CLASSES] for e in complete_ids]) for m in ['pca','vae']}
    rng=np.random.default_rng(2026091302); draws=rng.integers(0,len(complete_ids),(bootstrap,len(complete_ids)))
    fgrid=np.linspace(0,1,101); fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    labels=np.r_[np.zeros(len(complete_ids)),np.ones(len(complete_ids))]
    for ax,negative in zip(axes,['real_glitch','noise']):
        ni=CLASSES.index(negative); auc_boot={}
        for model,color in [('pca','#2878b5'),('vae','#d85b27')]:
            data=scores[model]; pred=np.r_[data[:,ni],data[:,2]]
            fpr,tpr,threshold=roc_curve(labels,pred,drop_intermediate=False)
            auc=roc_auc_score(labels,pred); boots=[]; btpr=[]
            for ids in draws:
                p=np.r_[data[ids,ni],data[ids,2]]
                boots.append(roc_auc_score(labels,p))
                f,t,_=roc_curve(labels,p); btpr.append(np.interp(fgrid,f,t))
            auc_boot[model]=np.asarray(boots)
            low,high=np.quantile(boots,[.025,.975])
            result['curves'][model+'_'+negative]=dict(auc=float(auc),auc_ci95=[float(low),float(high)],n_signal=len(data),n_negative=len(data))
            pd.DataFrame(dict(fpr=fpr,tpr=tpr,threshold=threshold)).to_csv(out/f'roc_{model}_{negative}.csv',index=False)
            lo,hi=np.quantile(btpr,[.025,.975],axis=0)
            ax.plot(fpr,tpr,color=color,label=f'{model.upper()}: AUC {auc:.3f} [{low:.3f}, {high:.3f}]')
            ax.fill_between(fgrid,lo,hi,color=color,alpha=.12)
        delta=auc_boot['vae']-auc_boot['pca']
        result['curves']['vae_minus_pca_'+negative]=dict(auc_difference=float(result['curves']['vae_'+negative]['auc']-result['curves']['pca_'+negative]['auc']),
            paired_ci95=np.quantile(delta,[.025,.975]).tolist())
        ax.plot([0,1],[0,1],ls=':',color='.5'); ax.set(xlabel='Background acceptance fraction',ylabel='Signal recovery fraction',
            title='Signal vs '+('real blips' if negative=='real_glitch' else 'off-trigger background'),xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8,loc='lower right')
    fig.suptitle(f'Paired complete-group ROC: {len(complete_ids)}/100 groups\nShading: pointwise 95% group-bootstrap intervals',fontsize=12)
    fig.savefig(out/'roc.png',dpi=180);fig.savefig(out/'roc.pdf');plt.close(fig)
    save(out/'roc_summary.json',result)
    print(json.dumps(status,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--outdir',type=Path,default=OUT);p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args();summarize(a.outdir,a.bootstrap)
