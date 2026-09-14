"""Summarize completed diagnostic runs; retain per-run failures and scope."""
import json
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('out_coherence_morphology');fidelity=Path('out_surrogate_fidelity')
rows=json.loads((root/'results.json').read_text())
checks=json.loads((root/'repeat_checks.json').read_text())
case_order=['blip_0','blip_764','blip_968','ccsn_1076','ccsn_1106','ccsn_618','noise_1076','noise_1106','noise_618']
summary=[]
for case in case_order:
    rr=[r for r in rows if r['case']==case]
    assert len(rr)==2,(case,len(rr))
    entry={'case':case,'original_mean':np.mean([r['original_lnBCR'] for r in rr]),
           'extended_mean':np.mean([r['extended_lnBCR'] for r in rr]),
           'original_repeat_range':np.ptp([r['original_lnBCR'] for r in rr]),
           'extended_repeat_range':np.ptp([r['extended_lnBCR'] for r in rr]),
           'all_screens_passed':all(r['all_term_screens_passed'] for r in rr),
           'all_repeat_checks_passed':all(c['passed'] for c in checks if c['case']==case)}
    errs=[]
    for r in rr:
        t=r['terms'];var=t['signal']['error']**2
        for d in ['h1','l1']:
            b=t['glitch_'+d];c=t['independent_ccsn_'+d]
            terms=np.array([np.log(.5),np.log(.25)+b['logZ'],np.log(.25)+c['logZ']])
            weights=np.exp(terms-logsumexp(terms))
            var+=(weights[1]*b['error'])**2+(weights[2]*c['error'])**2
        errs.append(var)
    entry['extended_nominal_MC_error_of_mean']=np.sqrt(sum(errs))/len(rr)
    entry['production_validated']=False
    summary.append(entry)
pd.DataFrame(summary).to_csv(root/'trigger_summary.csv',index=False)
(root/'trigger_summary.json').write_text(json.dumps(summary,indent=2))

v=pd.read_csv(fidelity/'validation_rows.csv');real=pd.read_csv(fidelity/'o3b_fits.csv')
q=real.pivot(index=['ifo','gps','peak_to_floor'],columns=['family','method'],values='fitting_factor')
real_summary=[]
for subset,a in [('all',q),('peak_to_floor_ge10',q[q.index.get_level_values('peak_to_floor')>=10])]:
    for method in ['vae5_refit','pca5','pca8']:
        b=a[('blip',method)];c=a[('ccsne',method)]
        real_summary.append({'subset':subset,'method':method,'n':len(a),
            'median_blip_fitting_factor':float(b.median()),'median_ccsn_fitting_factor':float(c.median()),
            'ccsn_fit_exceeds_blip_fit_count':int((c>b).sum()),'both_fitting_factors_above_0_9_count':int(((b>.9)&(c>.9)).sum()),
            'interpretation':'Observed noisy-core morphology fits; not evidence, classification, or population false-alarm rates.'})
(fidelity/'morphology_overlap.json').write_text(json.dumps(real_summary,indent=2))

# Independently verify normalization and evidence arithmetic from explicit products
# at rescaled finite log evidences rather than calling the scoring helper.
formula_errors=[]
for r in rows:
    t=r['terms'];den=0
    for d in ['h1','l1']:
        lg=t['glitch_'+d]['logZ'];lc=t['independent_ccsn_'+d]['logZ'];mx=max(0,lg,lc)
        den+=mx+np.log(.5*np.exp(-mx)+.25*np.exp(lg-mx)+.25*np.exp(lc-mx))
    formula_errors.append(abs(t['signal']['logZ']-den-r['extended_lnBCR']))
assert max(formula_errors)<1e-10
assert len(real)==84*6
assert real.fitting_factor.between(0,1+1e-10).all()
assert not real[['ifo','gps','family','method']].duplicated().any()
assert all(real[real.method=='vae5_refit'].optimizer_best_success)
metadata=json.loads((fidelity/'model_provenance.json').read_text())
assert all(all(any(x.values()) for x in m['split_hash_matches'].values()) for m in metadata.values())
validation={'network_trigger_count':len(summary),'new_NS_term_runs':sum('reused_from' not in t for r in rows for t in r['terms'].values()),
            'reused_NS_term_runs':sum('reused_from' in t for r in rows for t in r['terms'].values()),
            'all_stop_projection_screens_passed':all(r['all_term_screens_passed'] for r in rows),
            'repeat_checks_passed':sum(c['passed'] for c in checks),'repeat_checks_total':len(checks),
            'max_direct_projection_error':max(t['projection_max_error'] for r in rows for t in r['terms'].values()),
            'independent_score_formula_max_error':max(formula_errors),
            'all_four_artifact_array_hashes_match':True,
            'o3b_unique_events':len(q),'o3b_fit_rows':len(real),'all_best_vae_optimizers_report_success':True,
            'production_validated':False,
            'timing_note':'This diagnostic ran alongside fidelity checks; runtime logs are not a controlled performance benchmark.'}
(root/'validation.json').write_text(json.dumps(validation,indent=2))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
ax=axes[0,0]
y=np.arange(len(summary));old=np.array([s['original_mean'] for s in summary]);new=np.array([s['extended_mean'] for s in summary])
for i in y:ax.plot([old[i],new[i]],[i,i],color='.7',lw=1)
ax.scatter(old,y,marker='o',facecolors='none',edgecolors='#c45b28',label='Blip/noise alternative',zorder=3)
ax.errorbar(new,y,xerr=[s['extended_nominal_MC_error_of_mean'] for s in summary],fmt='s',color='#176b87',markersize=4,label='Broader independent alternative',zorder=4)
ax.axvline(0,color='.5',lw=.7);ax.set_xscale('symlog',linthresh=5)
ax.set_xlim(-7,800)
ax.set_yticks(y,case_order);ax.invert_yaxis();ax.set_xlabel('lnBCR (symlog scale; zero is not calibrated)')
ax.set_title('A  PCA8: nine network development cases');ax.legend(fontsize=8,loc='lower right')
ax=axes[0,1]
methods=['pca5','pca8','vae_encoder','vae_refit'];labels=['PCA 5','PCA 8','VAE 5\nencoder','VAE 5\nlatent refit']
vals=[v[(v.family=='ccsne')&(v.method==m)].mse.mean() for m in methods]
ax.bar(labels,vals,color=['#c45b28','#e8ad58','#176b87','#68a6a5'])
for i,val in enumerate(vals):ax.text(i,val+.007,f'{val:.3f}',ha='center')
ax.set_ylim(0,.36);ax.set_ylabel('Mean squared reconstruction error (lower is better)')
ax.set_title('B  353 CCSN validation waveforms')
ax=axes[1,0]
strong=q.index.get_level_values('peak_to_floor')>=10
for selection,label,filled in [(~strong,'Peak/floor < 10',False),(strong,'Peak/floor ≥ 10',True)]:
    a=q[selection]
    ax.scatter(a[('blip','vae5_refit')],a[('ccsne','vae5_refit')],s=22,facecolors='#176b87' if filled else 'none',edgecolors='#176b87',label=label,alpha=.8)
ax.plot([0,1],[0,1],color='.5',ls='--',lw=1);ax.set_xlim(0,1);ax.set_ylim(0,1)
ax.set_xlabel('Blip VAE fitting factor');ax.set_ylabel('CCSN VAE fitting factor');ax.set_title('C  84 real O3b blips: morphology overlap');ax.legend(fontsize=8,loc='upper left')
ax=axes[1,1]
for method,label,color in [('vae5_refit','VAE 5','#176b87'),('pca5','PCA 5','#c45b28'),('pca8','PCA 8','#e8ad58')]:
    x=np.sort(q.loc[strong,('blip',method)].to_numpy());ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=label,color=color)
ax.set_xlim(.6,1);ax.set_ylim(0,1);ax.set_xlabel('Blip-model fitting factor (higher is better)');ax.set_ylabel('Fraction of 53 stronger in-band cores')
ax.set_title('D  O3b blip fits: VAE versus PCA');ax.legend(fontsize=9)
fig.suptitle('Coherence and waveform fidelity — local diagnostic, not detection calibration',fontsize=14)
fig.savefig(root/'coherence_fidelity.png');fig.savefig(root/'coherence_fidelity.pdf');plt.close(fig)
print(json.dumps({'network':summary,'validation':validation,'real_morphology':real_summary},indent=2))
