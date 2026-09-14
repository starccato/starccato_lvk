"""Paired ROC comparison of current evidence rankings and recovered SNR."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/'out_roc_100/cluster_results'
CLASSES=['real_glitch','noise','inj_ccsn']


def step_envelope(fpr,tpr,grid):
    unique=np.unique(fpr)
    top=np.array([np.max(tpr[fpr==f]) for f in unique])
    return top[np.clip(np.searchsorted(unique,grid,side='right')-1,0,len(top)-1)]


def main():
    rows=json.loads((OUT/'followup_term_summary.json').read_text())
    snr=json.loads((OUT/'coherent_snr_results.json').read_text())
    assert len(snr)==294,'Do not silently restrict to the earliest completed SNR cases'
    lookup={r['case']:r for r in snr}
    ids=sorted({r['event'] for r in rows});assert len(ids)==98
    table={m:{(r['event'],r['category']):r['lnBCR'] for r in rows if r['model']==m} for m in ['pca','vae']}
    data={m:np.array([[table[m][(e,c)] for c in CLASSES] for e in ids]) for m in table}
    data['snr']=np.array([[lookup[e+'_'+c]['coherent_snr'] for c in CLASSES] for e in ids])
    rng=np.random.default_rng(2026091402);draws=rng.integers(0,98,(2000,98));labels=np.r_[np.zeros(98),np.ones(98)]
    grid=np.linspace(0,1,101);summary={'groups':98,'curves':{},'snr_definition':'Recovered coherent matched-filter SNR in mean+PCA8 subspace; fixed PSD, maximizing waveform coefficients/time/polarization; not cWB','bootstrap':'2000 paired whole-group draws; pointwise empirical step bands',
        'snr_median_timed_seconds':float(np.median([r['seconds'] for r in snr])),
        'snr_p90_timed_seconds':float(np.quantile([r['seconds'] for r in snr],.9)),
        'snr_max_direct_error':float(max(r['direct_snr_error'] for r in snr))}
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for ax,ni in zip(axes,[0,1]):
        boot={}
        for m,name,color in [('pca','PCA lnBCR','#277bb6'),('vae','VAE lnBCR','#d85b27'),('snr','PCA-subspace coherent SNR','#328454')]:
            arr=data[m];values=np.r_[arr[:,ni],arr[:,2]];f,t,threshold=roc_curve(labels,values,drop_intermediate=False)
            auc=roc_auc_score(labels,values);bauc=[];btpr=[]
            for draw in draws:
                v=np.r_[arr[draw,ni],arr[draw,2]];bauc.append(roc_auc_score(labels,v));bf,bt,_=roc_curve(labels,v);btpr.append(step_envelope(bf,bt,grid))
            boot[m]=np.array(bauc);low,high=np.quantile(bauc,[.025,.975])
            # Most permissive strict threshold with <=5% observed background.
            cutoff=np.sort(arr[:,ni])[::-1][4]
            summary['curves'][m+'_'+CLASSES[ni]]=dict(auc=float(auc),auc_ci95=[float(low),float(high)],
                threshold_strictly_greater_than=float(cutoff),signal_efficiency_at_background_le_5percent=float(np.mean(arr[:,2]>cutoff)),empirical_background_fraction=float(np.mean(arr[:,ni]>cutoff)))
            pd.DataFrame(dict(fpr=f,tpr=t,threshold=threshold)).to_csv(OUT/f'followup_roc_{m}_{CLASSES[ni]}.csv',index=False)
            ax.plot(f,t,color=color,label=f'{name}: {auc:.3f}');lo,hi=np.quantile(btpr,[.025,.975],axis=0);ax.fill_between(grid,lo,hi,color=color,alpha=.09,step='post')
        for m in ['pca','vae']:
            summary['curves'][m+'_minus_snr_'+CLASSES[ni]]=dict(paired_auc_difference_ci95=np.quantile(boot[m]-boot['snr'],[.025,.975]).tolist())
        ax.plot([0,1],[0,1],':',color='.55');ax.set(xlabel='Empirical background acceptance fraction',ylabel='Signal recovery fraction',title='Signal vs '+('real blips' if ni==0 else 'off-trigger background'),xlim=(0,1),ylim=(0,1));ax.legend(loc='lower right',fontsize=8)
    fig.suptitle('Same 98 event groups; evidence ranking versus recovered coherent SNR\nShading: pointwise 95% paired-group bootstrap intervals',fontsize=12)
    fig.savefig(OUT/'roc_with_coherent_snr.png',dpi=180);fig.savefig(OUT/'roc_with_coherent_snr.pdf');plt.close(fig)
    (OUT/'coherent_snr_comparison.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
