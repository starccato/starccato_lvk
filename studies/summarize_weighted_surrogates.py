"""Collect completed matched ranking results and retain every numerical gate."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from run_frozen_coherence import pair_ok
from coherence_morphology_check import TERMS, scores

OUT=Path('out_weighted_surrogate_comparison')


def collect():
    rows=[]; checks=[]; statuses={}
    for label,directory in [('PCA8 time','ranking_time'),('PCA8 weighted','ranking_weighted'),('VAE5 time','vae_ranking_time_full'),('VAE5 weighted','vae_ranking_weighted_full')]:
        path=OUT/directory
        complete=path/'complete.json'; stopped=path/'stopped.json'
        statuses[label]=json.loads(complete.read_text()) if complete.exists() else json.loads(stopped.read_text()) if stopped.exists() else {'status':'running or not started'}
        for result in sorted(path.glob('*_*.json')):
            r=json.loads(result.read_text())
            if not isinstance(r,dict) or 'terms' not in r:continue
            for term,pair in r['terms'].items():
                assert len(pair)==2
                checks.append({'model':label,'case':r['case'],'term':term,'passed':bool(pair_ok(pair)),
                               'repeat_difference':abs(pair[0]['logZ']-pair[1]['logZ']),
                               'max_projection_error':max(v['projection_max_error'] for v in pair),
                               'both_dlogz':all(v['diagnostics']['dlogz_reached'] for v in pair),
                               'any_budget':any(v['diagnostics']['sample_budget_reached'] for v in pair)})
            if set(TERMS)-r['terms'].keys():continue
            bcr=[scores({t:r['terms'][t][i] for t in TERMS})['extended_lnBCR'] for i in [0,1]]
            assert np.isclose(np.mean(bcr),r['extended_lnBCR'])
            means={t:np.mean([v['logZ'] for v in pair]) for t,pair in r['terms'].items()}
            variances={t:sum(v['error']**2 for v in pair)/4 for t,pair in r['terms'].items()}
            variance=variances['signal']
            for detector in ['h1','l1']:
                g,c='glitch_'+detector,'independent_ccsn_'+detector
                denominator=np.logaddexp(np.log(.5),np.logaddexp(np.log(.25)+means[g],np.log(.25)+means[c]))
                variance+=np.exp(2*(np.log(.25)+means[g]-denominator))*variances[g]
                variance+=np.exp(2*(np.log(.25)+means[c]-denominator))*variances[c]
            rows.append({'model':label,'case':r['case'],'event':r['case'].rsplit('_',2)[0] if r['category']=='inj_ccsn' else r['case'].removesuffix('_'+r['category']),
                         'category':r['category'],'lnBCR':np.mean(bcr),'quoted_mc_error':np.sqrt(variance),'repeat_delta':abs(bcr[0]-bcr[1]),
                         'one_pass_seconds':sum(np.mean([v['seconds_including_audit'] for v in pair]) for pair in r['terms'].values()),
                         'passed':all(pair_ok(pair) for pair in r['terms'].values()),
                         'manifest_sha256':r['manifest_sha256'],
                         **{t+'_lnZ':np.mean([v['logZ'] for v in pair]) for t,pair in r['terms'].items()}})
    frame=pd.DataFrame(rows);check=pd.DataFrame(checks)
    if len(frame):assert frame.groupby('case').manifest_sha256.nunique().max()==1
    frame.to_csv(OUT/'ranking.csv',index=False);check.to_csv(OUT/'term_checks.csv',index=False)
    (OUT/'status.json').write_text(json.dumps(statuses,indent=2))
    return frame,check,statuses


def main():
    p=argparse.ArgumentParser();p.add_argument('--require-finished',action='store_true');args=p.parse_args()
    frame,checks,status=collect()
    if args.require_finished:
        assert all('status' not in s for s in status.values()),status
    f=json.loads((OUT/'fidelity_summary.json').read_text())
    selection=json.loads((OUT/'selection.json').read_text())
    labels={'PCA5 time':'pca_time5','PCA8 time':'pca_time8','PCA5 weighted':'pca_weighted5','PCA8 weighted':'pca_weighted8',
            'VAE5 time':f"vae_time_seed{selection['time']['seed']}",'VAE5 weighted':f"vae_weighted_seed{selection['weighted']['seed']}",'Shipped VAE5':'vae_shipped'}
    lines=['# Matched surrogate weighting and ranking comparison','',
           'This study changes the CCSN surrogate while holding the real-blip PCA8 prior, likelihood band, detector data, polarization/time/amplitude priors, and broader incoherent denominator fixed. It does not edit the manuscript or replace shipped models. All results remain a development comparison, not a final independent ranking evaluation.','',
           'The completed experiment contains 18 PCA rankings and six VAE rankings on nine unique data cases. All 120 selected term pairs pass the prescribed numerical screens. Weighting improves waveform reconstruction for both architectures but does not consistently improve ranking. On the matched L1_781 triple, the weighted VAE changes injection lnBCR from 14.82 to 14.30 and real-blip lnBCR from -24.13 to -5.23. PCA remains much faster in this pilot. No candidate replaces the working reference.','',
           '## Design','',
           'Four fresh VAE5 models were trained: two seeds each for time MSE and a quadratic weighted objective. Identical seeds use identical initializations, minibatch permutations, capacity schedules, and training duration (300 epochs). Both objectives select checkpoints and seeds by the same weighted error on an internal development split. The original 1411 training rows are split into 1129 fit / 282 development rows; the 353 catalogue validation rows are evaluated only after this selection. These 353 rows have already informed earlier development and the shipped VAE checkpoint, so they are not a pristine final test. Without physical simulation metadata, row separation also does not establish family separation.','',
           'The weighted objective is 0.1 time-domain MSE plus 0.9 spectral error in 300–800 Hz, normalized by the mean fit-set spectral power. Inverse PSDs from the six development background detector segments are smoothed over 16 Hz, normalized per detector, and averaged; this learns a representative analysis-band metric, not the exact likelihood of any trigger. The quadratic metric retains a positive time-domain floor. Both PCA5 and PCA8 are fitted to exactly the same 1129 rows under each objective. No waveform rows or injections are renormalized for the comparison.','',
           'Known sky, uniform polarization, plus-only source, 0.4 s segment taper and the existing 20 ms time window are retained. Per-detector denominator weights remain 0.5 noise + 0.25 blip + 0.25 independent CCSN. The coherent VAE has a standard Gaussian latent prior. Its independent counterpart marginalizes an equal positive/negative waveform-polarity mixture; it does not omit one polarity.','',
           '## Held-out waveform fidelity','',
           '| Model | Median weighted error | 90th-percentile error | Median band overlap | 10th-percentile overlap | Full-waveform MSE |', '|---|---:|---:|---:|---:|---:|']
    for label,name in labels.items():
        s=f['models'][name]
        lines.append(f"| {label} | {s['median_weighted_error']:.3f} | {s['p90_weighted_error']:.3f} | {s['median_band_ff']:.3f} | {s['p10_band_ff']:.3f} | {s['mean_mse']:.3f} |")
    lines += ['', 'VAE overlaps here use encoder-mean reconstructions; PCA uses projection under its own training metric. They are not maximized fitting factors or Bayes factors. The selected weighted VAE passes the prespecified median-and-90th-percentile error screen against its matched time-objective control, triggering the nonlinear evidence follow-up. Weighted PCA8 has lower errors than either VAE and a better lower tail of band overlap. Weighting helps both model families; it does not establish an architectural VAE advantage. Full-waveform VAE MSE worsens substantially, so the result is specific to this analysis band.','',
              '## Ranking results','',
              'The two PCA8 variants use the same nine cases (three event groups, each with real blip, background, and full injection). The VAE follow-up uses the complete L1_781 triple, beginning with the hard injection as an evidence screen. Every changed term requires two NS500/slices10 runs with dlogZ=0.1 and direct/accelerated projection checks; VAE processing stops if a pair fails the existing repeat tolerance max(0.5, three combined quoted errors). No failed VAE estimate is silently promoted to a ranking. The unchanged blip terms and completed VAE injection signal screen are explicitly reused.','',
              '| Case | PCA8 time | PCA8 weighted | VAE5 time | VAE5 weighted |', '|---|---:|---:|---:|---:|']
    for case,g in frame.groupby('case',sort=True):
        v={r.model:f'{r.lnBCR:.2f}' for _,r in g.iterrows()}
        lines.append('| '+case+' | '+' | '.join(v.get(k,'—') for k in ['PCA8 time','PCA8 weighted','VAE5 time','VAE5 weighted'])+' |')
    lines += ['', 'The dash denotes no complete ranking in this bounded study, not zero evidence. These are different normalized waveform priors, so their evidences need not agree. Reconstruction gains can raise both coherent and independent-transient evidences; the complete ratio determines the ranking. A zero lnBCR cut is not a calibrated search threshold.','',
              'Statuses: `'+json.dumps(status,sort_keys=True)+'`.','',
              f"Selected term pairs recorded: {len(checks)}; failed pair screens: {int((~checks.passed).sum()) if len(checks) else 0}. Maximum projection error: {checks.max_projection_error.max():.3g}. Repeated seeds and dlogZ do not prove global mode coverage or nonlinear evidence accuracy.",'',
              '## Runtime and limitations','',
              '| Model | Median one-pass-equivalent seconds | Completed cases |','|---|---:|---:|']
    for model,g in frame.groupby('model'):
        lines.append(f'| {model} | {g.one_pass_seconds.median():.1f} | {len(g)} |')
    lines += ['', 'Times include setup, sampling and audits, average the two selected repeats per term, and include recorded times for reused terms. Concurrent local jobs contended for resources; different models currently cover different case subsets. Compare the matched L1_781 rows in ranking.csv rather than interpreting these medians as a hardware-controlled speed ratio. Acquisition and offline training are excluded. Four 300-epoch VAE training durations are retained in training_results.json.','',
              'Additional fixed/free-time, prior-free optimization diagnostics are retained in shape_time and shape_weighted. Some unconstrained VAE fits reach enormous latent norms; they lie far outside meaningful standard-Gaussian prior mass and must not be interpreted as evidence-quality fits. These optimizations are finite multistart searches, not certified global optima. The earlier catalogue-reference-time ambiguity remains a required diagnostic.','',
              'The PSD weighting, waveform diagnostics, and ranking cases all belong to an already examined development cohort. No final false-positive rate, detection efficiency, independent-family generalization, or superiority over burst-search methods is established. A separate frozen cohort is needed after model selection.','',
              '## Reproduction','',
              '- `plan.json`, `metric.npz`, `selection.json`, per-model histories/artifacts: training design and provenance.',
              '- `fidelity.csv`, `fidelity_summary.json`: all 353 waveform rows for every candidate.',
              '- `ranking.csv`, `term_checks.csv`, per-run JSON/NPZ: complete evidence values and numerical screens.',
              '- `python studies/summarize_weighted_surrogates.py --require-finished` rebuilds this report after runs finish.',
              '- Two focused mathematical tests validate weighted-PCA covariance/optimality and the normalized VAE polarity mixture.',
              '- Initial signal-screen completion hit a NumPy-bool JSON serialization error after all results were saved; completion metadata was repaired without rerunning or altering numerical results. The original screen source and logs are retained.']
    posteriors=pd.read_csv(OUT/'hard_injection_posteriors.csv')
    lines += ['', '## Reference-time ambiguity persists', '',
              '| Model | Seed | Signal ln(Z/Z_noise) | Median reference offset (ms) | 5–95% interval (ms) | Fraction above +6 ms |', '|---|---:|---:|---:|---:|---:|']
    for _,r in posteriors.iterrows():
        lines.append(f'| {r.model} | {r.seed} | {r.logZ:.2f} | {r.time_median_ms:.2f} | {r.time_p05_ms:.2f} to {r.time_p95_ms:.2f} | {r.fraction_offset_above_6ms:.3f} |')
    lines += ['', 'Neither weighted model recovers the injected reference time for this difficult waveform. The weighted models place posterior mass near both +5 and +7 ms. These summaries retain each seed, so passing the evidence-repeat screen does not conceal differing mode weights. VAE posterior latent norms are ordinary (median about 2); the enormous norms found by unconstrained overlap optimization are not representative posterior draws.','']
    shape_check=OUT/'posterior_shape_check.csv'
    if shape_check.exists():
        lines += ['| VAE objective | Seed | Median intrinsic overlap of posterior draws | Best draw overlap | Best draw latent norm |', '|---|---:|---:|---:|---:|']
        for _,r in pd.read_csv(shape_check).iterrows():
            lines.append(f'| {r.objective} | {r.seed} | {r.median_intrinsic_band_overlap:.3f} | {r.best_draw_intrinsic_band_overlap:.3f} | {r.best_draw_latent_norm:.2f} |')
        lines += ['', 'These compare the noiseless intrinsic injected shape with actual NS waveform draws, weighting by the true injected detector responses; they are not network likelihoods. The weighted VAE reaches overlap about 0.85 at ordinary latent norm. NS also finds better time-objective fits than the separate finite multistart overlap optimizer did, so that optimizer underestimated available capacity. Neither diagnostic removes the several-millisecond alignment offset, and improved overlap still does not guarantee better signal-versus-blip odds.','']
    profile=OUT/'likelihood_profile.json'
    if profile.exists():
        lines += ['## Warm likelihood profile', '', '| Family | Objective | Batch size | Warm microseconds per evaluation |', '|---|---|---:|---:|']
        for r in json.loads(profile.read_text()):
            lines.append(f"| {r['family']} | {r['objective']} | {r['batch_size']} | {r['median_warm_microseconds_per_evaluation']:.2f} |")
        lines += ['', 'Each timing blocks on the device result, after a separate compile/first-call measurement. Batch throughput is a diagnostic opportunity, not an achieved sampler speedup. Current signal NS runs require about 1.6–1.8 million evaluations for PCA and 2.0–2.4 million for VAE. The VAE signal terms take roughly 94–122 s versus 6–10 s for PCA in this local run; the evaluation-count difference alone does not explain the runtime gap.','']
    components=OUT/'vae_component_profile.json'
    if components.exists():
        lines += ['| Isolated weighted-VAE component | Warm microseconds per evaluation, batch 128 |', '|---|---:|']
        for r in json.loads(components.read_text()):
            lines.append(f"| {r['component']} | {r['warm_microseconds_per_evaluation']:.2f} |")
        lines += ['', 'These separately compiled timings are not additive because of compiler fusion. Decoder evaluation is only part of the total: the existing compact detector projection and amplitude marginalization still cost time. A frequency-domain training representation alone would not remove those terms.','']
    lines += ['## Decision supported by this experiment', '',
              'Analysis-band weighting improves held-out reconstruction for both architectures, but the complete PCA odds are mixed: all three matched injection scores decrease and the L1_781 real-blip score rises substantially. Therefore do not replace the current full-PCA reference simply because weighted reconstruction error is lower. The nonlinear VAE results must be read together with the complete independent-transient denominator, runtime and repeated-seed limitations. Additional VAE speed work should target the repeatedly evaluated likelihood/decoder path, not assume that offline waveform generation or an FFT rewrite alone will solve the integration problem.']
    importance_file=OUT/'prior_importance_results.json'
    if importance_file.exists():
        importance=json.loads(importance_file.read_text())
        comparisons=[]
        lines += ['', '## Cheap prior-importance estimator', '',
                  'Four independent batches of 8192 exact prior draws evaluate the same VAE targets, including the existing amplitude and noise-scale marginalization. Each normalized joint density is divided by its latent/time/polarization proposal prior. The screen requires ESS at least 5% of the total draws, maximum normalized weight below 0.01, and logZ batch range below max(0.1, five estimated logZ standard errors). These empirical screens cannot rule out unseen rare modes. The results below never replace the NS ranking terms.', '',
                  '| Objective | Case | Term | Importance lnZ | NS lnZ | Difference | ESS / 32768 | Screen |', '|---|---|---|---:|---:|---:|---:|---|']
        for r in importance:
            path=OUT/f"vae_ranking_{r['objective']}_full"/f"{r['case']}.json"
            reference=json.loads(path.read_text()) if path.exists() else {}
            pair=reference.get('terms',{}).get(r['term'])
            ref=np.mean([v['logZ'] for v in pair]) if pair else np.nan
            difference=r['logZ']-ref
            comparisons.append({**{k:r[k] for k in ['objective','case','term','logZ','ess','screen_passed','setup_seconds','evaluation_including_compile_seconds']},'ns_logZ':ref,'difference':difference})
            lines.append(f"| {r['objective']} | {r['case']} | {r['term']} | {r['logZ']:.3f} | {ref:.3f} | {difference:.3f} | {r['ess']:.0f} | {r['screen_passed']} |")
        pd.DataFrame(comparisons).to_csv(OUT/'importance_comparison.csv',index=False)
        lines += ['', 'Noise-only integrals are much easier than the loud transients in this pilot. Concentrated high-SNR posteriors can leave only one or a few effective prior draws, giving severely biased log evidences. A successful noise-only screen is not a general fast-evidence solution; signal/glitch terms still need a proposal covering the posterior modes or the reference sampler. Setup and evaluation timings for each term are retained in importance_comparison.csv.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    plt.rcdefaults();plt.rcParams.update({'font.size':10})
    chosen=['PCA8 time','PCA8 weighted','VAE5 time','VAE5 weighted']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    raw=pd.read_csv(OUT/'fidelity.csv')
    for label in chosen:
        values=np.sort(raw[raw.model==labels[label]].band_fitting_factor)
        axes[0].plot(values,np.arange(1,len(values)+1)/len(values),label=label)
    axes[0].set(xlabel='Band overlap of held-out reconstruction',ylabel='Cumulative fraction',xlim=(0,1),ylim=(0,1))
    axes[0].legend(fontsize=8);axes[0].set_title('353 held-out waveform checks')
    categories=['real_glitch','noise','inj_ccsn']
    for offset,label in zip([-.24,-.08,.08,.24],chosen):
        g=frame[(frame.model==label)&frame['case'].str.startswith('L1_781_')]
        axes[1].errorbar([categories.index(c)+offset for c in g.category],g.lnBCR,yerr=g.quoted_mc_error,fmt='o',capsize=2,label=label)
    axes[1].set_xticks(range(3),['Real blip','Background','Full injection'])
    axes[1].set_ylabel('ln BCR');axes[1].axhline(0,color='.6',lw=.7);axes[1].set_title('Same L1_781 data triple')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'comparison.png',dpi=180);fig.savefig(OUT/'comparison.pdf')
    print(json.dumps(status,indent=2));print(frame[['model','case','lnBCR','passed']].to_string(index=False))


if __name__=='__main__':main()
