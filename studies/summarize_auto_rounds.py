"""Recompute scores and summarize the bounded taper/tail comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out_auto_rounds'
RUNS = {'full_taper04': 24, 'full_taper08': 9, 'early_taper04': 9, 'split_taper04': 9}


def mixture_results(frame):
    rows = []
    full_cases = set(frame[frame.run == 'full_taper04']['case'])
    early_cases = set(frame[frame.run == 'early_taper04']['case'])
    for case in sorted(full_cases & early_cases):
        full = json.loads((OUT / 'full_taper04' / f'{case}.json').read_text())
        early = json.loads((OUT / 'early_taper04' / f'{case}.json').read_text())
        assert full['manifest_sha256'] == early['manifest_sha256']
        values, variances, branch = [], [], []
        for i in [0, 1]:
            sf, se = full['terms']['signal'][i], early['terms']['signal'][i]
            weights = softmax([sf['logZ'], se['logZ']])
            value = logsumexp([sf['logZ'], se['logZ']]) - np.log(2)
            variance = (weights[0] * sf['error']) ** 2 + (weights[1] * se['error']) ** 2
            branch.append(weights[0])
            for d in ['h1', 'l1']:
                b = full['terms']['glitch_' + d][i]
                cf = full['terms']['independent_ccsn_' + d][i]
                ce = early['terms']['independent_ccsn_' + d][i]
                logits = [np.log(.5), np.log(.25) + b['logZ'], np.log(.125) + cf['logZ'], np.log(.125) + ce['logZ']]
                w = softmax(logits)
                value -= logsumexp(logits)
                variance += (w[1] * b['error']) ** 2 + (w[2] * cf['error']) ** 2 + (w[3] * ce['error']) ** 2
            values.append(value); variances.append(variance)
        rows.append({'case': case, 'event': full['event']['id'], 'category': full['category'],
                     'lnBCR': float(np.mean(values)), 'quoted_mc_error': float(np.sqrt(sum(variances)) / 2),
                     'posterior_full_branch_given_signal': float(np.mean(branch)),
                     'passed': full['all_term_checks_passed'] and early['all_term_checks_passed']})
    return pd.DataFrame(rows)


def read_results(require_complete):
    records, checks, configurations = [], [], {}
    for name, expected in RUNS.items():
        directory = OUT / name
        if not (directory / 'results.json').exists():
            assert not require_complete, f'Missing {name}'
            continue
        config = json.loads((directory / 'config.json').read_text()); configurations[name] = config
        results = json.loads((directory / 'results.json').read_text())
        if require_complete:
            assert (directory / 'complete.json').exists() and len(results) == expected
        for r in results:
            scores, variances = [], []
            for repeat in [0, 1]:
                terms = {t: pair[repeat] for t, pair in r['terms'].items()}
                value = terms['signal']['logZ']; variance = terms['signal']['error'] ** 2
                for detector in ['h1', 'l1']:
                    b, c = terms['glitch_' + detector], terms['independent_ccsn_' + detector]
                    logits = np.array([np.log(.5), np.log(.25) + b['logZ'], np.log(.25) + c['logZ']])
                    weight = softmax(logits)
                    value -= logsumexp(logits)
                    variance += (weight[1] * b['error']) ** 2 + (weight[2] * c['error']) ** 2
                scores.append(value); variances.append(variance)
            np.testing.assert_allclose(np.mean(scores), r['extended_lnBCR'], atol=1e-10)
            terms_seconds = 0.
            for term, pair in r['terms'].items():
                delta = abs(pair[0]['logZ'] - pair[1]['logZ'])
                tolerance = max(.5, 3 * np.hypot(pair[0]['error'], pair[1]['error']))
                passed = all(x['valid'] and x['diagnostics']['dlogz_reached'] and
                             not x['diagnostics']['sample_budget_reached'] and x['projection_max_error'] < .01 for x in pair)
                checks.append({'run': name, 'case': r['case'], 'term': term, 'passed': passed and delta <= tolerance,
                               'delta': delta, 'tolerance': tolerance, 'refined': pair[0]['nlive'] == 1000,
                               'max_projection_error': max(x['projection_max_error'] for x in pair)})
                terms_seconds += sum(x['seconds_including_audit'] for x in pair) / 2
            records.append({'run': name, 'variant': config['variant'], 'taper': config['roll_off'],
                            'event': r['event']['id'], 'case': r['case'], 'category': r['category'],
                            'manifest_sha256': r['manifest_sha256'], 'lnBCR': float(np.mean(scores)),
                            'quoted_mc_error': float(np.sqrt(sum(variances)) / 2),
                            'repeat_delta': float(abs(scores[0] - scores[1])), 'passed': r['all_term_checks_passed'],
                            'one_pass_diagnostic_seconds': terms_seconds,
                            'injected_snr': r['event']['target_network_snr'] if r['category'] == 'inj_ccsn' else None,
                            **{t + '_lnZ_relative_to_noise': float(np.mean([v['logZ'] for v in pair])) for t, pair in r['terms'].items()}})
    frame, checkframe = pd.DataFrame(records), pd.DataFrame(checks)
    # No ablation may change the actual data or injected waveform.
    assert frame.groupby('case').manifest_sha256.nunique().max() == 1
    frame.to_csv(OUT / 'all_scores.csv', index=False)
    checkframe.to_csv(OUT / 'all_term_checks.csv', index=False)
    return frame, checkframe, configurations


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    frame, checks, configs = read_results(args.require_complete)
    tail = json.loads((OUT / 'tail_summary.json').read_text())
    snr = pd.read_csv(OUT / 'tail_injected_snr.csv')
    base = frame[frame.run == 'full_taper04'].set_index('case')
    deltas = []
    for _, r in frame[frame.run != 'full_taper04'].iterrows():
        if r['case'] not in base.index:
            continue
        b = base.loc[r['case']]
        error = float(np.hypot(r.quoted_mc_error, b.quoted_mc_error))
        deltas.append({'run': r.run, 'event': r.event, 'case': r['case'], 'category': r.category,
                       'delta_lnBCR': r.lnBCR - b.lnBCR, 'combined_quoted_mc_error': error,
                       'exceeds_one_or_three_errors': bool(abs(r.lnBCR - b.lnBCR) > max(1, 3 * error))})
    pd.DataFrame(deltas).to_csv(OUT / 'changes_from_full_taper04.csv', index=False)
    summary = {'cases_by_run': frame.groupby('run').size().to_dict(),
               'all_selected_checks_passed': bool(checks.passed.all()),
               'refined_pairs': checks[checks.refined].to_dict('records'),
               'maximum_projection_error': float(checks.max_projection_error.max()),
               'median_one_pass_seconds': frame.groupby('run').one_pass_diagnostic_seconds.median().to_dict(),
               'production_validated': False, 'changes': deltas}
    mixture = mixture_results(frame)
    mixture.to_csv(OUT / 'early_full_mixture.csv', index=False)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    lines = ['# Automatic taper and CCSN-tail development rounds', '',
             'All three development rounds are complete: 51 model/case combinations on 24 unique data cases from eight event groups. The 0.4 s taper cures the large short-window leakage in these examples. Neither early-only nor split early/late PCA improves every ranking. Full PCA8 with the longer taper remains the working reference; late-waveform representation and timing ambiguity remain unresolved.', '',
             'The same saved data and full injections are used throughout. This is a controlled model-development experiment, not a real coincident search or false-alarm calibration. New acquisition workflows permit time-shifted detector noise; no new acquisition was needed for these comparisons.', '',
             '## What was tested', '',
             'Round 1 repeats all 24 usable cases with a 0.4 s segment taper and tests 0.8 s on three complete real-blip/background/injection triples. Round 2 audits all 353 held-out CCSN waveforms. Round 3 compares early-only and decorrelated early/late Gaussian surrogates on H1_409, L1_781 and L1_315, representing SNR 8/16/32 and both early- and late-dominated waveforms. The initial plan and subsequent decisions are retained alongside the results.', '',
             'Known sky is fixed and polarization is integrated. Source cross polarization remains zero. The 300–800 Hz band, PSDs, amplitude/time/noise-scale priors and incoherent mixture weights (0.5 noise + 0.25 blip + 0.25 independent CCSN per detector) stay fixed. No injected tail is removed or signal renormalized for an ablation.', '',
             'Full uses PCA8 on the original standardized training rows. Early uses PCA8 after a gate that stays one through +10 ms from the stored alignment centre and fades to zero at +15 ms. Split uses four early and four late Gaussian coefficients, independent of one another but shared across detectors under the coherent hypothesis. Both alternate priors are fitted on training rows only, without renormalizing the gated waveforms.', '',
             'Gaussian coefficient integration is analytic conditional on nuisance variables. The remaining evidence integrals use NS500 with two seeds and dlogZ=0.1, with the existing NS1000 refinement for failed term pairs. This study does not validate the nonlinear VAE evidence integral.', '',
             '## Evidence checks and results', '',
             f"Completed cases: {summary['cases_by_run']}. All selected term checks pass: {summary['all_selected_checks_passed']}. Refined pairs: {len(summary['refined_pairs'])}. Maximum audited direct-versus-accelerated likelihood difference: {summary['maximum_projection_error']:.3g}. These checks screen numerical failures but do not prove that every posterior mode was found.", '',
             '| Event | Class | Full, 0.4 s | Full, 0.8 s | Early, 0.4 s | Split, 0.4 s |',
             '|---|---|---:|---:|---:|---:|']
    for case, group in frame.groupby('case', sort=False):
        values = {r.run: f'{r.lnBCR:.2f}' for _, r in group.iterrows()}
        lines.append('| ' + group.iloc[0].event + ' | ' + group.iloc[0].category + ' | ' +
                     ' | '.join(values.get(k, '—') for k in RUNS) + ' |')
    lines += ['', 'The CSV retains individual hypothesis log evidences relative to noise, quoted Monte Carlo errors, repeat differences and timings. An lnBCR=0 cut is not a calibrated detection threshold; a positive value in a noise example is not itself an established false-alarm rate.', '',
              '## Taper diagnosis and rejected candidate', '',
              'The earlier 10 ms taper let strong spectral structure spread into retained frequency bins. In the worst H1 background, 90.8% of its whitened band power lies in 450–550 Hz with a 10 ms taper; this falls to 18.1% with 0.4 s. The largest short-taper bins are near 490–500 Hz. This implicates leakage around narrow in-band structure, not simply low-frequency drift.', '',
              'A sixth-order 50 Hz zero-phase high-pass filter on buffered raw strain was tested as an alternative. It preserved the full injections in band to 2.4e-9 relative norm but left the worst short-taper mean band power near 66.6. It was rejected without evidence runs. Long-taper window-corrected noise means are near unity, but finite-window Fourier-bin correlations remain a likelihood approximation. Compare both lnZ and lnBCR across taper lengths before choosing a production configuration.', '',
              '## Is the tail useful?', '',
              'The cited rotational-CCSN study deliberately focuses on bounce and roughly the next 10 ms, discussing increasing stochasticity afterward. That motivates this ablation; it does not show that all later GW power is useless. [Nunes et al., 2024](https://arxiv.org/html/2403.04938v1)', '',
              f"Of 353 validation waveforms, {tail['early_td_power_below_half']} put more than half their time-domain power outside the retained early component, and {tail['peak_after_15ms']} peak after +15 ms. Frequency and PSD weighting matter: much of some tails is below our 300 Hz analysis cutoff. The table below therefore measures early-component SNR using each injection's actual detector PSDs, masks and antenna weights.", '',
              '| Event | Full injected SNR | Early-component SNR |', '|---|---:|---:|']
    for _, r in snr.iterrows():
        lines.append(f'| {r.event} | {r.full_network_snr:.2f} | {r.early_component_snr:.2f} |')
    lines += ['', 'The early and late band powers have cross terms, so their squared SNR ratios need not sum to one. The early-component SNR is not the result of injecting a renormalized early-only signal.', '',
              'A stochastic astrophysical waveform is still shared across detectors after the sky-dependent response and delay. Treating late waveform coefficients as uncertain is therefore different from treating each detector tail as independent noise. Split tests the former. It is a finite-rank Gaussian approximation, not a demonstrated physical stochastic-process model.', '',
              'The cached 1764-row CCSN archive stores arrays without per-waveform physical labels or bounce-time metadata. The gate uses its existing alignment convention. These tests cannot establish which rotation/EOS families generate each late-dominated example or provide a held-out-family validation. A bounce-only paper scope should use an explicitly defined physical catalogue selection rather than silently discarding tails from every signal.', '',
              '## VAE versus PCA and runtime', '',
              'The saved full-waveform CCSN reconstruction comparison favours the VAE mainly in the early region: latent-refit VAE early MSE 0.0946 versus PCA8 0.1345. Late-region errors are much closer, 0.2917 versus 0.3039. The encoder-only VAE late error is 0.3377. These are standardized waveform errors, not noise-weighted evidences, and no new VAE training was performed in these rounds.', '',
              f"Median one-pass-equivalent five-term diagnostic seconds: {summary['median_one_pass_seconds']}. Timings include setup/compilation/audits, average two selected repeats, and may include reused-term recorded times. Concurrent local jobs contended for resources. They exclude acquisition and the cost of discarded/refined runs; they are not an end-to-end production benchmark.", '',
              '## Files and reproduction', '',
              '- `out_auto_rounds/all_scores.csv` and `all_term_checks.csv`: complete per-case numerical audit.',
              '- `out_auto_rounds/changes_from_full_taper04.csv`: matched changes and quoted error screens.',
              '- `out_auto_rounds/tail_validation.csv`, `tail_injected_snr.csv`, `tail_summary.json`: information and reconstruction audits.',
              '- `out_auto_rounds/conditioned_data_audit.json`, `taper_spectrum.json`: retained rejected-candidate and spectral checks.',
              '- Each run directory contains configuration/source hashes, original/refined term results and posterior samples.', '',
              'Run `uv run --no-sync python studies/summarize_auto_rounds.py --require-complete` from starccato_lvk to verify and rebuild this report. No default models, production preprocessing settings, commits, pushes or cluster jobs are changed by this study.']
    if len(mixture):
        lines += ['', '## Fixed early/full mixture diagnostic', '',
                  'Combine numerical evidences as Z_signal = (Z_full + Z_early)/2, and apply the same mixture to each independent-CCSN alternative. This preserves the outer noise/blip/CCSN weights. The coherent hypothesis shares its model branch across detectors; the incoherent hypothesis allows each detector its own branch. The blip hypothesis uses its original full-run evidence, since it is unchanged. These are not averages of lnBCR. Weights were fixed equally before the late-dominated early-model injection results were examined.', '',
                  '| Event | Class | Mixture lnBCR | P(full branch given signal,data) |', '|---|---|---:|---:|']
        for _, r in mixture.iterrows():
            lines.append(f'| {r.event} | {r.category} | {r.lnBCR:.2f} | {r.posterior_full_branch_given_signal:.3f} |')
        lines += ['', 'The mixture costs both component evidence calculations in deployment; assembling this diagnostic from saved runs costs no new sampling. Branch probabilities are conditional on the signal hypothesis, not astrophysical detection probabilities. Selecting this or another model from these cases still requires a subsequent frozen evaluation.']
    taper_changes = [r for r in deltas if r['run'] == 'full_taper08']
    lines += ['', '## Residual taper dependence', '',
              f"Of {len(taper_changes)} matched 0.4-to-0.8 s comparisons, {sum(r['exceeds_one_or_three_errors'] for r in taper_changes)} exceeds the diagnostic screen max(1 lnBCR unit, three combined quoted errors)."]
    for r in taper_changes:
        if r['exceeds_one_or_three_errors']:
            lines.append(f"The exception is {r['case']}: delta lnBCR = {r['delta_lnBCR']:.3f}, combined quoted error {r['combined_quoted_mc_error']:.3f}.")
    lines += ['', 'The large short-taper problem is resolved in these examples, but exact taper independence is not established. Individual noise-relative lnZ values can change more than lnBCR because some effects cancel between hypotheses. No exact finite-window covariance validation has been completed.', '',
              '## Timing and conditional-evidence diagnosis', '',
              'Posterior time offsets below are relative to the actual injected template reference. They are not inferred physical bounce times, since the cached catalogue lacks that metadata.', '',
              '| Event | Model | Median reference-time offset (ms) | 5–95% interval (ms) |', '|---|---|---:|---:|']
    times = pd.read_csv(OUT / 'injection_time_audit.csv')
    for _, r in times.iterrows():
        if r.event in ['H1_409', 'L1_781', 'L1_315'] and r.run != 'full_taper08':
            lines.append(f'| {r.event} | {r.run} | {r.offset_median_ms:.3f} | {r.offset_5pct_ms:.3f} to {r.offset_95pct_ms:.3f} |')
    fixed = json.loads((OUT / 'fixed_time/results.json').read_text())
    assert len(fixed) == 4 and all(r['passed'] for r in fixed)
    lines += ['', 'A follow-up fixes time to the known injected reference and integrates the remaining signal parameters, including polarization. The uniform time-prior density is removed when conditioning. This changes the signal hypothesis and is not a replacement lnBCR: its denominator has not been recomputed.', '',
              '| Injection | Model | Time-marginal signal ln(Z/Z_noise) | Fixed-reference signal ln(Z/Z_noise) |', '|---|---|---:|---:|']
    for r in fixed:
        matched = frame[(frame['case'] == r['case']) & (frame.run == r['variant'] + '_taper04')].iloc[0]
        conditional = np.mean([v['logZ'] for v in r['terms']])
        lines.append(f"| {matched.event} | {r['variant']} | {matched.signal_lnZ_relative_to_noise:.3f} | {conditional:.3f} |")
    lines += ['', 'All eight conditional-evidence runs reach dlogZ=0.1 and pass the selected repeat/projection screens. The bounce-dominated control has strong evidence at the correct reference time. For L1_781, both fixed-time evidences are near noise, while the time-marginal fits shift several milliseconds and rank strongly. The data support a coherent transient, but these surrogates do not faithfully recover its injected morphology and reference time. This is evidence of model mismatch/time ambiguity, not evidence of a new timestamp or integration bug.', '',
              '## Fits optimized in the actual likelihood band', '',
              'A further diagnostic optimizes the noiseless injected shape using the actual 300–800 Hz masks, PSDs and antenna weights. It permits a free signed amplitude. VAE5 uses four latent starts at fixed reference time and eight with time free within ±10 ms. PCA uses an unconstrained mean-plus-basis span and a 0.25 ms grid for free time. These prior-free fitting factors measure achievable representation in this bounded optimization, not evidence, posterior probability, or certified global optima.', '',
              '| Injection | Model | Fixed-reference fitting factor | Free-time fitting factor | Free-time offset (ms) |', '|---|---|---:|---:|---:|']
    shapes = pd.read_csv(OUT / 'noise_weighted_shapes.csv')
    assert len(shapes) == 24
    for (event, model), group in shapes.groupby(['event', 'model'], sort=False):
        fixed_shape = group[~group.free_time].iloc[0]
        free_shape = group[group.free_time].iloc[0]
        lines.append(f'| {event} | {model} | {fixed_shape.fitting_factor:.3f} | {free_shape.fitting_factor:.3f} | {free_shape.time_ms:.3f} |')
    lines += ['', 'For the hard L1_781 example, the best located VAE fixed-time fit has latent norm 8.72, and its free-time fit has norm 5.16. Such excursions are strongly penalized by a standard Gaussian latent prior. Thus even these fitting factors do not imply a successful VAE evidence calculation. Full-waveform reconstruction MSE alone misses this in-band failure. No VAE was retrained in this study.', '',
              '## Decision after these rounds', '',
              'Keep the full PCA8 model and 0.4 s taper as the current comparison baseline, with 0.8 s retained as a sensitivity check. Do not adopt a universal early-time cutoff: the L1_781 injection has full network SNR 16 but only about 2 in its early component, and the early-only model weakens real-blip rejection from lnBCR -16.18 to -5.04. The split model also has no consistent advantage; at SNR 32 its injection lnBCR is about 20.67 versus 24.99 for full PCA8. The fixed early/full mixture inherits weaker blip rejection in this example and costs both models.', '',
              'A defensible narrower bounce-focused scope needs physical catalogue metadata and an explicit source selection. For a broader CCSN scope, prioritize training/validation in the actual likelihood band, adequate coverage of late-dominated shapes, and a coherent uncertain-tail model. A frequency-domain decoder architecture alone would not address the demonstrated representation/prior mismatch. Preserve the current analytical Gaussian integration path as a reference for any new nonlinear VAE estimator.', '',
              'These are development results on eight event groups, not a frozen estimate of misclassification rates or a globally best model. No large OzSTAR campaign or default replacement is justified by these checks alone. The new time and shape diagnostics are saved in injection_time_audit.csv, fixed_time/results.json and noise_weighted_shapes.csv under out_auto_rounds.']
    (ROOT / 'docs/automatic_taper_tail_rounds.md').write_text('\n'.join(lines) + '\n')
    plt.rcdefaults(); plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    selected = ['H1_409', 'L1_781', 'L1_315']
    for ax, category in zip(axes, ['real_glitch', 'noise', 'inj_ccsn']):
        for offset, (run, label) in zip([-.2, 0, .2], [('full_taper04', 'Full PCA8'), ('early_taper04', 'Early PCA8'), ('split_taper04', 'Early4 + late4')]):
            g = frame[(frame.run == run) & (frame.category == category)].set_index('event')
            available = [e for e in selected if e in g.index]
            if not available:
                continue
            g = g.loc[available]
            ax.errorbar([selected.index(e) + offset for e in available], g.lnBCR, yerr=g.quoted_mc_error, fmt='o', capsize=2, label=label)
        ax.set_xticks(range(3), selected, rotation=35, ha='right')
        ax.set_title({'real_glitch': 'Real blips', 'noise': 'Off-trigger background', 'inj_ccsn': 'Full CCSN injections'}[category])
        ax.set_ylabel('ln BCR'); ax.axhline(0, color='.6', lw=.8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / 'tail_evidence_comparison.png', dpi=180)
    fig.savefig(OUT / 'tail_evidence_comparison.pdf')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
