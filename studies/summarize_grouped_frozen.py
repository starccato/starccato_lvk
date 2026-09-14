"""Summarize completed frozen runs without changing models, cuts, or scores."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out_frozen_paired_coherence'
COHORTS = ['out_frozen_coherence', 'out_frozen_paired_coherence']
TERMS = ['signal', 'glitch_h1', 'glitch_l1', 'independent_ccsn_h1', 'independent_ccsn_l1']


def main():
    qc = json.loads((OUT / 'input_validation.json').read_text())
    quality = {r['event']: r for r in qc}
    records, refinements, runs = [], [], []
    for cohort in COHORTS:
        directory = ROOT / cohort
        unavailable = json.loads((directory / 'analysis/unavailable.json').read_text())
        rows = json.loads((directory / 'analysis/results.json').read_text())
        plan = json.loads((directory / 'cohort.json').read_text())
        assert len(rows) == (len(plan['events']) - len(unavailable)) * 3
        for r in rows:
            values, variances = [], []
            for repeat in [0, 1]:
                term = {t: r['terms'][t][repeat] for t in TERMS}
                s = term['signal']['logZ']
                v = term['signal']['error'] ** 2
                denominator = 0.
                for d in ['h1', 'l1']:
                    b, c = term['glitch_' + d], term['independent_ccsn_' + d]
                    logits = np.array([np.log(.5), np.log(.25) + b['logZ'], np.log(.25) + c['logZ']])
                    denominator += logsumexp(logits)
                    w = softmax(logits)
                    v += (w[1] * b['error']) ** 2 + (w[2] * c['error']) ** 2
                values.append(s - denominator)
                variances.append(v)
            np.testing.assert_allclose(np.mean(values), r['extended_lnBCR'], atol=1e-10)
            q = quality[r['event']['id']]
            selected_seconds = sum(p['seconds_including_audit'] for pair in r['terms'].values() for p in pair)
            original_seconds = sum(p.get('seconds_including_audit', 0) for pair in r['original_terms'].values() for p in pair)
            extra = 0.
            for t in TERMS:
                pair = r['terms'][t]
                runs.extend(r['original_terms'][t])
                if pair[0].get('nlive') == 1000:
                    runs.extend(pair)
                    extra += sum(p.get('seconds_including_audit', 0) for p in pair)
                    old = r['original_terms'][t]
                    refinements.append({'case': r['case'], 'term': t,
                                        'original_delta': abs(old[0]['logZ'] - old[1]['logZ']),
                                        'selected_delta': abs(pair[0]['logZ'] - pair[1]['logZ'])})
            records.append({'cohort': cohort, 'event': r['event']['id'], 'category': r['category'],
                            'lnBCR': float(np.mean(values)), 'quoted_mc_error_on_mean': float(np.sqrt(sum(variances)) / 2),
                            'repeat_delta': float(abs(values[0] - values[1])), 'original_lnBCR': r['original_lnBCR'],
                            'passed': r['all_term_checks_passed'],
                            'target_snr': r['event']['target_network_snr'] if r['category'] == 'inj_ccsn' else None,
                            'h1_injected_snr': q['injected_snr']['H1'] if r['category'] == 'inj_ccsn' else None,
                            'l1_injected_snr': q['injected_snr']['L1'] if r['category'] == 'inj_ccsn' else None,
                            'catalog_peak_frequency': r['event']['peak_frequency'],
                            'host_peak_offset_ms': q['real_glitch_timing_annotation']['host_band_peak_offset_ms'],
                            'selected_one_repeat_equivalent_seconds': selected_seconds / 2,
                            'total_audit_seconds': original_seconds + extra})
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / 'trigger_scores.csv', index=False)
    summary = {'n_cases': len(records), 'n_events': frame.event.nunique(),
               'all_selected_checks_passed': bool(frame.passed.all()), 'refinements': refinements,
               'total_ns_runs': len(runs),
               'all_runs_dlogz_reached': all(r.get('diagnostics', {}).get('dlogz_reached', False) for r in runs),
               'maximum_projection_error': max(r.get('projection_max_error', np.inf) for r in runs),
               'classes': {c: {'n': len(g), 'min': g.lnBCR.min(), 'max': g.lnBCR.max(),
                                'median': g.lnBCR.median()} for c, g in frame.groupby('category')},
               'one_repeat_equivalent_seconds': frame.selected_one_repeat_equivalent_seconds.describe().to_dict(),
               'production_validated': False}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    events = list(dict.fromkeys(frame.event))
    styles = [('real_glitch', 'Real blip', '#bd493b', 's'), ('noise', 'Off-trigger background', '#666666', 'o'),
              ('inj_ccsn', 'Coherent CCSN injection', '#166b9b', '^')]
    for offset, (category, label, color, marker) in zip([-.2, 0, .2], styles):
        g = frame[frame.category == category].set_index('event').loc[events]
        axes[0].errorbar(np.arange(len(events)) + offset, g.lnBCR, yerr=g.quoted_mc_error_on_mean,
                         fmt=marker, color=color, label=label, capsize=2, markersize=5)
    axes[0].axhline(0, color='.65', lw=.8)
    axes[0].set_xticks(range(len(events)), events, rotation=50, ha='right')
    axes[0].set_ylabel('ln BCR (fixed broader alternative)')
    axes[0].set_title('Initial 10 ms taper: 24 audit cases')
    axes[0].legend(fontsize=8, loc='upper right')
    fits = pd.read_csv(ROOT / 'out_grouped_blip_fidelity/o3b_fits.csv')
    for method, label in [('vae5_refit', 'VAE5, latent refit'), ('pca5', 'PCA5'), ('pca8', 'PCA8')]:
        values = np.sort(fits[fits.method == method].fitting_factor)
        axes[1].step(values, np.arange(1, len(values) + 1) / len(values), where='post', label=label)
    axes[1].set(xlabel='Observed-data fitting factor', ylabel='Fraction of 84 real blips',
                title='Models trained on the corrected O3a split', xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(fontsize=9)
    fig.savefig(OUT / 'grouped_frozen_comparison.png', dpi=180)
    fig.savefig(OUT / 'grouped_frozen_comparison.pdf')
    plt.close(fig)
    lines = ['# Corrected blip training and frozen local coherence pilot', '',
             'This is a local numerical and model check, not a calibrated false-alarm rate or a production VAE evidence result.', '',
             'The blip split leakage is repaired and three VAE candidates are trained. The most consequential new finding is an inadequate 10 ms FFT taper: boundary leakage inflates background power and suppresses coherent-injection scores despite successful nested-sampling diagnostics. A separately labelled 0.4 s taper sensitivity test appears at the end of this report. The original 24-case table is retained as an audit, not promoted to final campaign results.', '',
             '## Training repair and VAE/PCA comparison', '',
             'Physical O3a events are split before learned preprocessing and sign augmentation: 97 training events and 25 validation events (194/50 signed rows). The denoiser and conditioning scale use training events only. The fixed-split loader rejects overlapping group IDs and conflicting resplit arguments; artifacts embed split provenance. No shipped model weights or registry defaults were replaced.', '',
             'Three VAE5 seeds were trained for 1000 epochs. Seed 0 was selected solely by validation encoder MSE: 0.02635, versus 0.02707 and 0.02716. PCA5 and PCA8 on the same split give 0.02325 and 0.01178. These denoised-target validation losses are not directly comparable to the old leaked split.', '',
             'On the existing 84-event O3b development sample (38 H1, 46 L1), median fitting factors are VAE5 0.8286, PCA5 0.8300, PCA8 0.8401. For the 53 stronger observed cores, medians are 0.8937, 0.8920, 0.8961. These are prior-free fits to noisy data, not evidences or classification rates. O3b was not used to select the new training seed, but this sample has been examined before. There is no demonstrated VAE advantage for blips in this comparison.', '',
             'For context, the saved 353-waveform CCSN validation comparison uses the unchanged shipped model (current hash matches its saved provenance). Mean standardized waveform MSE is VAE5 encoder 0.2037, VAE5 latent refit 0.1799, PCA5 0.2968 and PCA8 0.2076. This supports retaining the VAE for CCSN representation studies, but those prior-free waveform errors do not establish more accurate or faster VAE evidences. CCSN training was not repeated in this update.', '',
             '## Frozen network experiment', '',
             'The first six catalogue draws yielded two usable paired events; four failed acquisition because coincident data were unavailable/nonfinite. Their records remain in out_frozen_coherence. A separate six-event draw was frozen conditional on public H1/L1 data availability before its evidence evaluation. It excludes the earlier local pilot and 84-event sample; historical campaign scores were not consulted, but it is not a blind historical test set. Results from the two draws are labelled separately below.', '',
             'Each usable event supplies the real trigger, a window 100 s earlier, and a raw held-out CCSN catalogue waveform injected into that earlier window. The two source draws use distinct waveforms within each draw. Known sky is fixed, polarization is integrated uniformly on [0, pi), and source cross polarization is zero. The time prior is 20 ms, log amplitude is Normal(0,5), and detector noise scales have IG(100,99) priors. The likelihood uses 300–800 Hz in 4 s at 4096 Hz.', '',
             'Both waveform families use rank-8 linear Gaussian PCA surrogates. Gaussian latent integration is analytic conditional on nuisance variables; NS integrates the remaining variables. Thus total lnZ is still numerical. The incoherent mixture is fixed per detector at 0.5 noise + 0.25 blip + 0.25 independent CCSN-shaped transient, with equal independent polarity weights. In noise-normalized evidence units, lnBCR = ln(Z_signal/Z_noise_network) - sum_d ln[0.5 + 0.25 Z_blip,d/Z_noise,d + 0.25 Z_CCSN,d/Z_noise,d].', '',
             f"All {len(records)} completed cases pass the selected term screens: dlogZ <= 0.1, direct-versus-accelerated projection error < 0.01, and two-seed agreement within max(0.5, 3 combined quoted errors). {len(refinements)} of {len(records)*5} term pairs required the prescribed NS1000/slices20 refinement from NS500/slices10. All originals are retained. These checks do not prove global evidence accuracy or quantify all numerical error.", '',
             '| Draw | Event | Real blip lnBCR | Background lnBCR | Injection lnBCR | Injected H1 / L1 SNR |',
             '|---|---|---:|---:|---:|---:|']
    for event in events:
        g = frame[frame.event == event].set_index('category')
        i = g.loc['inj_ccsn']
        draw = 'First' if i.cohort == COHORTS[0] else 'Availability'
        lines.append(f"| {draw} | {event} | {g.loc['real_glitch','lnBCR']:.2f} | {g.loc['noise','lnBCR']:.2f} | {i.lnBCR:.2f} | {i.h1_injected_snr:.2f} / {i.l1_injected_snr:.2f} |")
    lines += ['', 'The CSV includes quoted Monte Carlo errors, differences between repeats, the original narrower score, and diagnostic timings. The plot error bars propagate quoted term errors to the mean of two scores; they omit model error and undiscovered modes. Zero is not a calibrated detection threshold.', '',
              '## Input checks and limits', '',
              'All eight injection inputs pass independent cross-detector Fourier deprojection, target-SNR, identical-PSD, shared-epoch, and bundle-hash checks. L1_791 has its strongest local in-band observed peak at -72.5 ms, outside the +/-10 ms arrival window; its score cannot establish rejection of an accurately centred blip. This peak is an annotation, not a fitted waveform centre. Other host peaks lie within 10 ms.', '',
              'The 100 s offsets are real off-trigger backgrounds, not certified Gaussian noise. In particular, L1_1122 background L1 mean whitened band power is 12.1, and L1_315 background H1 mean power is 66.6 (medians 1.31 and 1.58). Follow-up time-series inspection localizes 92% and 97% of their band power to the outer 0.5 s at each edge. Increasing the taper from 0.01 s to 0.4 s reduces these means to 0.923 and 0.936 (1.055 and 1.069 after dividing by mean-square window). This strongly implicates boundary spectral leakage, which the median-only quality check and dlogZ convergence both miss. The original table remains an audit result, not a validated production preprocessing configuration. See input_caveats.pdf and taper_audit.json.', '',
              'H1_838 demonstrates the geometry limitation: network SNR 16 consists of H1 SNR 0.87 and L1 SNR 15.98, producing only modest coherence support. Known sky constrains delays and antenna patterns but cannot create information in an insensitive detector. Scores at different SNRs here also use different source waveforms, skies and backgrounds, so this is not a controlled SNR curve.', '',
              'Eight real blips and eight off-trigger backgrounds cannot estimate a rare-event false-alarm rate. Injections share their background windows, so the 24 cases are not 24 independent events. The eight injections use six distinct catalogue waveforms: indices 248 and 160 repeat across the two draws. L1_781 gives only lnBCR 0.40 despite balanced detector SNRs 11.84/10.77, so antenna geometry alone does not explain all weak scores. The broader hypothesis reduces morphological mismatch risk, but these results do not establish a universal misclassification rate.', '',
              '## Runtime and next decision', '',
              f"The selected five-term, one-repeat-equivalent diagnostic runtime has median {frame.selected_one_repeat_equivalent_seconds.median():.1f} s and range {frame.selected_one_repeat_equivalent_seconds.min():.1f}–{frame.selected_one_repeat_equivalent_seconds.max():.1f} s. This sums half the two-repeat term times, including setup, compilation and projection audits. Local jobs overlapped; downloads, all repeats/refinements and cohort orchestration are excluded. It is not an end-to-end production speed benchmark.", '',
              'Use PCA8 as the fast evidence baseline and retain the corrected VAE5 as a candidate. A VAE-specific paper claim still needs a demonstrated CCSN representation or ranking benefit plus validated VAE evidence integration; this PCA result does not resolve nonlinear VAE integration. Before a large OzSTAR campaign, resolve the demonstrated taper sensitivity and define trigger timing/data-quality handling, then freeze an evaluation protocol with SNR and weaker-detector-SNR strata, held-out signal families, and enough background exposure to calibrate a threshold. Do not tune mixture weights on this pilot.', '',
              'Validation: 26 scoped core tests and 15 scoped downstream tests passed (three core download tests needed an approved network-enabled rerun). Tests include fixed-split preservation, overlap rejection, and invariance of the learned denoiser to validation-only perturbations. No cluster submission, commit, push, or default-model replacement was performed.', '',
              '## Reproducible artifacts', '',
              '- `../blip_train_grouped/selection.json`: seed selection, trained models and hashes.',
              '- `out_grouped_blip_fidelity/`: 84-event raw-data fidelity comparisons and split audit.',
              '- `out_frozen_coherence/` and `out_frozen_paired_coherence/`: frozen cohorts, acquisition failures, data/model hashes, posterior samples and all original/refined evidence terms.',
              '- `out_frozen_paired_coherence/trigger_scores.csv`, `summary.json`, `input_validation.json`: compact results and independent input checks.',
              '- `out_frozen_paired_coherence/grouped_frozen_comparison.pdf`: figure.', '',
              'Rebuild the completed-run summary with `uv run --no-sync python studies/summarize_grouped_frozen.py` from starccato_lvk.']
    sensitivity_dir = ROOT / 'out_frozen_taper_sensitivity'
    if (sensitivity_dir / 'analysis/unavailable.json').exists():
        newer = json.loads((sensitivity_dir / 'analysis/results.json').read_text())
        assert len(newer) == 6
        sensitivity = []
        lines += ['', '## Matched taper sensitivity (post-hoc diagnostic)', '',
                  'A separate saved run repeats L1_1122, L1_781 and L1_315 backgrounds/injections with a 0.4 s taper. The two worst boundary-leakage cases and the balanced-SNR16 weak-score case were selected after inspecting the pilot. Strain, PSDs, injections and statistical priors are identical; PSDs are not manually rescaled. The noise-scale parameter can absorb the window-power change. Window-induced frequency correlations remain a Whittle-likelihood approximation, requiring explicit validation for final calibration.', '',
                  '| Event | Case | 0.01 s taper lnBCR | 0.4 s taper lnBCR | All selected checks pass |',
                  '|---|---|---:|---:|---|']
        for r in newer:
            old = frame[(frame.event == r['event']['id']) & (frame.category == r['category'])].iloc[0]
            sensitivity.append({'event': old.event, 'category': old.category, 'old_lnBCR': old.lnBCR,
                                'longer_taper_lnBCR': r['extended_lnBCR'], 'passed': r['all_term_checks_passed']})
            lines.append(f"| {old.event} | {old.category} | {old.lnBCR:.2f} | {r['extended_lnBCR']:.2f} | {r['all_term_checks_passed']} |")
        lines += ['', 'Across all 16 original off-trigger detector windows, changing the taper to 0.4 s puts window-corrected mean band power in 1.004–1.153 (the 10 ms range was 1.100–66.794). This is direct evidence for a preprocessing defect in the short-taper configuration. The six-case evidence sensitivity is not a revalidation of every real blip or the whole cohort. Production defaults remain unchanged; the next frozen evaluation should validate the longer taper and its likelihood normalization across all classes before cluster-scale calibration.']
        summary['taper_sensitivity'] = sensitivity
        pd.DataFrame(sensitivity).to_csv(sensitivity_dir / 'comparison.csv', index=False)
        (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
        taper_rows = pd.DataFrame(json.loads((OUT / 'taper_audit.json').read_text()))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
        for _, group in taper_rows.groupby(['event', 'detector']):
            ax[0].plot(group.roll_off, group.window_corrected_mean, '.-', color='.65', alpha=.6)
        for event, detector, color in [('L1_1122', 'L1', '#166b9b'), ('L1_315', 'H1', '#bd493b')]:
            g = taper_rows[(taper_rows.event == event) & (taper_rows.detector == detector)]
            ax[0].plot(g.roll_off, g.window_corrected_mean, 'o-', color=color, label=f'{event}, {detector}')
        ax[0].axhline(1, ls=':', color='black', lw=1)
        ax[0].set(yscale='log', xlabel='Taper duration per edge (s)', ylabel='Window-corrected mean band power',
                  title='Same 16 off-trigger detector windows')
        ax[0].legend(fontsize=8)
        for item in sensitivity:
            if item['category'] != 'inj_ccsn':
                continue
            ax[1].plot([0, 1], [item['old_lnBCR'], item['longer_taper_lnBCR']], 'o-', label=item['event'])
        ax[1].axhline(0, color='.6', lw=.8)
        ax[1].set_xticks([0, 1], ['10 ms taper', '400 ms taper'])
        ax[1].set(ylabel='ln BCR', title='Three identical coherent injections')
        ax[1].legend(fontsize=8)
        fig.savefig(sensitivity_dir / 'taper_comparison.png', dpi=180)
        fig.savefig(sensitivity_dir / 'taper_comparison.pdf')
        plt.close(fig)
    (ROOT / 'docs/grouped_blip_and_frozen_coherence.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
