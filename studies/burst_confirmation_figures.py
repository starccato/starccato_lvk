"""Audit compact confirmation outputs and render the paper's static figures.

Run from starccato_lvk with uv run --no-sync python studies/burst_confirmation_figures.py.
No fits, new sampling, thresholds optimized for signals, or changes to the cohort.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'out_burst_confirmation'
SUMMARY = DATA/'summary'
OUT = DATA/'figures'
LABELS = {'snr': 'Recovered SNR', 'logB_SN': r'$\ln B_{S/N}$',
          'coherence_llr': 'Fitted coherence', 'logB_CI': r'$\ln B_{C/I}$',
          'logB_CGN': r'$\ln B_{C/(G,N)}$', 'lnBCR': 'lnBCR',
          'logB_SGN': 'Local signal / blip-noise odds'}
COLORS = {'snr': '#555555', 'logB_SN': '#0072B2', 'coherence_llr': '#999999',
          'logB_CI': '#CC79A7', 'logB_CGN': '#D55E00', 'lnBCR': '#009E73',
          'logB_SGN': '#D55E00'}
STYLES = {'snr': ':', 'logB_SN': '--', 'coherence_llr': '-.',
          'logB_CI': '-.', 'logB_CGN': '--', 'lnBCR': '-', 'logB_SGN': '-'}


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT/f'{name}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': False, 'pdf.fonttype': 42})
    plan, status = read(DATA/'cohort.json'), read(SUMMARY/'status.json')
    scores = pd.read_csv(SUMMARY/'score_ablation/scores.csv')
    local_scores = pd.read_csv(SUMMARY/'score_ablation/single_detector_scores.csv')
    metrics = read(SUMMARY/'score_ablation/summary.json')
    single = read(SUMMARY/'single_detector_metrics.json')
    assert digest(DATA/'cohort.json') == read(DATA/'launch.json')['cohort_sha256']
    term_rows, case_rows, missing, refined = [], [], [], []
    for e in plan['events']:
        manifest = DATA/'data'/e['id']/'manifest.json'
        if not manifest.exists():
            assert not any((DATA/'analysis/pca'/f"{e['id']}_{c}.json").exists() for c in plan['classes'])
            missing.append(e['id'])
            continue
        m = read(manifest)
        assert m['cohort_sha256'] == digest(DATA/'cohort.json')
        assert m['injection']['validation_index'] == e['ccsn_validation_index']
        for category in plan['classes']:
            path = DATA/'analysis/pca'/f"{e['id']}_{category}.json"
            row = read(path)
            assert row['complete'] and row['all_term_checks_passed']
            assert row['manifest_sha256'] == digest(manifest)
            snr = read(DATA/'snr'/path.name)
            assert snr['case'] == row['case'] and snr['category'] == category
            assert snr['provenance']['manifest_sha256'] == digest(manifest)
            assert max(snr['direct_snr_error'], *snr['single_detector_direct_snr_error'].values()) < .01
            stored = scores[(scores.event == e['id']) & (scores.category == category)].iloc[0]
            np.testing.assert_allclose(stored['snr'], snr['coherent_snr'], atol=1e-10, rtol=0)
            # Recompute ratios directly from raw per-repeat terms, without the collector helper.
            z = {k: np.array([a['logZ'] for a in pair]) for k, pair in row['terms'].items()}
            g = np.stack([z['glitch_h1'], z['glitch_l1']])
            c = np.stack([z['independent_ccsn_h1'], z['independent_ccsn_l1']])
            denom = logsumexp(np.stack([np.full_like(g, np.log(.5)), np.log(.25)+g, np.log(.25)+c]), axis=0).sum(axis=0)
            np.testing.assert_allclose(stored['lnBCR'], (z['signal']-denom).mean(), atol=1e-8, rtol=0)
            np.testing.assert_allclose(stored['logB_SN'], z['signal'].mean(), atol=1e-8, rtol=0)
            np.testing.assert_allclose(stored['logB_CI'], (z['signal']-c.sum(axis=0)).mean(), atol=1e-8, rtol=0)
            for detector in ['H1', 'L1']:
                if category == 'real_glitch' and detector != e['host']: continue
                local = local_scores[(local_scores.event == e['id']) & (local_scores.category == category) & (local_scores.detector == detector)].iloc[0]
                d = detector.lower()
                np.testing.assert_allclose(local['snr'], snr['single_detector_snr'][detector], atol=1e-10, rtol=0)
                np.testing.assert_allclose(local['logB_SGN'], (z['independent_ccsn_'+d]-np.logaddexp(np.log(.5),np.log(.5)+z['glitch_'+d])).mean(), atol=1e-8, rtol=0)
            attempts = {}
            for term, pair in row['terms'].items():
                original = row['original_terms'][term]
                tol = max(.5, 3*np.hypot(*[a['error'] for a in pair]))
                delta = abs(pair[0]['logZ']-pair[1]['logZ'])
                assert delta <= tol
                if any(a['nlive'] != 500 for a in pair):
                    refined.append(dict(case=row['case'], term=term))
                for a in pair:
                    assert a['valid'] and a['projection_max_error'] < .01
                    assert a['diagnostics']['dlogz_reached'] and not a['diagnostics']['sample_budget_reached']
                term_rows.append(dict(case=row['case'], term=term, repeat_delta=delta,
                                      repeat_tolerance=tol, projection_error=max(a['projection_max_error'] for a in pair)))
                for a in original+pair:
                    attempts[(term, a['seed'], a['nlive'])] = a
            seconds = sum(a.get('seconds_including_audit', 0) for a in attempts.values())
            record = dict(case=row['case'], event=e['id'], category=category, seconds=seconds,
                          target_snr=e['target_network_snr'], snr_seconds=snr['seconds'],
                          injected_h1=m['snr_by_detector']['inj_ccsn']['H1'],
                          injected_l1=m['snr_by_detector']['inj_ccsn']['L1'])
            record.update({k: float(stored[k]) for k in LABELS if k in stored})
            case_rows.append(record)
    assert sorted(missing) == sorted(status['excluded_groups'])
    assert len(case_rows) == status['numerically_valid_cases'] == 3*(100-len(missing))
    for key, metric in metrics['curves'].items():
        a = scores[scores.category == 'inj_ccsn'][metric['statistic']].to_numpy()
        b = scores[scores.category == metric['negative']][metric['statistic']].to_numpy()
        auc = mannwhitneyu(a, b).statistic/(len(a)*len(b))
        assert abs(auc-metric['auc']) < 1e-12
    for m in single:
        sub = local_scores[local_scores.detector == m['detector']]
        a = sub[sub.category == 'inj_ccsn'][m['statistic']].to_numpy()
        b = sub[sub.category == m['negative']][m['statistic']].to_numpy()
        assert abs(mannwhitneyu(a, b).statistic/(len(a)*len(b))-m['auc']) < 1e-12
    cases, terms = pd.DataFrame(case_rows), pd.DataFrame(term_rows)
    cases.to_csv(OUT/'case_metrics.csv', index=False)
    terms.to_csv(OUT/'term_checks.csv', index=False)
    audit = dict(groups=len(case_rows)//3, cases=len(case_rows), term_pairs=len(term_rows),
                 unavailable=missing, refined_terms=refined,
                 max_projection_error=float(terms.projection_error.max()),
                 max_repeat_delta=float(terms.repeat_delta.max()),
                 median_seconds=float(cases.seconds.median()), p90_seconds=float(cases.seconds.quantile(.9)),
                 median_snr_seconds=float(cases.snr_seconds.median()),
                 retained_snr_counts=cases[cases.category == 'inj_ccsn'].target_snr.value_counts().sort_index().to_dict(),
                 validation='All compact case manifests, final term diagnostics, saved ratios, SNR identities and network/local AUCs checked. Raw strain hashes were verified during ranking; raw strain was not downloaded again.',
                 generator_sha256=digest(Path(__file__)),
                 source_sha256={str(p.relative_to(DATA)): digest(p) for p in [DATA/'cohort.json', DATA/'reference_gate.json', SUMMARY/'score_ablation/scores.csv', SUMMARY/'score_ablation/summary.json']})
    np.testing.assert_allclose(audit['median_seconds'], read(SUMMARY/'timing.json')['median_recorded_seconds'])
    (OUT/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')

    # Main network ROC: exact empirical points, with AUC uncertainty in the companion table.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True)
    network_keys = ['snr', 'lnBCR']
    for ax, negative, title in zip(axes, ['real_glitch', 'noise'], ['Catalogued blips', 'Off-trigger background']):
        ax.plot([0, 1], [0, 1], color='.85', lw=.8)
        for k in network_keys:
            curve = pd.read_csv(SUMMARY/f'score_ablation/roc_pca_{negative}_{k}.csv')
            ax.plot(curve.fpr, curve.tpr, color=COLORS[k], ls=STYLES[k], lw=1.8, label=f"{LABELS[k]} (AUC {metrics['curves'][f'pca_{negative}_{k}']['auc']:.3f})")
        ax.set(xlim=(0, 1), ylim=(0, 1.02), title=title, xlabel='Background fraction above threshold')
    axes[0].set_ylabel('Fraction of injections recovered')
    for ax in axes: ax.legend(loc='lower right', frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, 'burst_network_roc')

    matched = []
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5), sharex=True, sharey=True)
    for row, negative in enumerate(['real_glitch', 'noise']):
        for col, detector in enumerate(['H1', 'L1']):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], color='.85', lw=.8)
            for k in ['snr', 'logB_SGN']:
                curve = pd.read_csv(SUMMARY/f'roc_{detector}_{negative}_{k}.csv')
                ax.plot(curve.fpr, curve.tpr, color=COLORS[k], ls=STYLES[k], lw=1.7, label=LABELS[k])
            pos = scores[scores.category == 'inj_ccsn'].lnBCR.to_numpy()
            selection = (scores.category == negative)
            if negative == 'real_glitch': selection &= scores.host == detector
            neg = scores.loc[selection, 'lnBCR'].to_numpy()
            fpr, tpr, thresholds = roc_curve(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos], drop_intermediate=False)
            matched.append(dict(detector=detector, negative=negative, network_auc=float(mannwhitneyu(pos, neg).statistic/(len(pos)*len(neg))), n_signal=len(pos), n_background=len(neg)))
            ax.set(xlim=(0, 1), ylim=(0, 1.02))
            if row == 0: ax.set_title(detector)
            else: ax.set_xlabel('Background fraction above threshold')
            if col == 0: ax.set_ylabel(('Blip comparison' if row == 0 else 'Noise comparison')+'\nFraction of injections recovered')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, -.075))
    fig.tight_layout()
    save(fig, 'burst_single_detector_roc')
    (OUT/'matched_network_comparison.json').write_text(json.dumps(matched, indent=2)+'\n')

    gate = read(DATA/'reference_gate.json')
    ref = pd.DataFrame(gate['checks'])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    term_order = ['signal', 'glitch_h1', 'glitch_l1', 'independent_ccsn_h1', 'independent_ccsn_l1']
    for j, t in enumerate(term_order):
        sub = ref[ref.term == t]
        axes[0].scatter(sub.delta/sub.tolerance, j+np.linspace(-.18, .18, len(sub)), s=15, color='#0072B2')
    axes[0].axvline(1, ls='--', color='.4')
    axes[0].set(yticks=range(5), yticklabels=['Coherent CCSN', 'H1 blip', 'L1 blip', 'H1 independent CCSN', 'L1 independent CCSN'],
                xlabel=r'$|\Delta\ln Z|$ / allowed tolerance', xlim=(-.02, 1.08), title='60 reference comparisons')
    categories = ['real_glitch', 'noise', 'inj_ccsn']
    axes[1].boxplot([cases[cases.category == c].seconds/60 for c in categories], tick_labels=['Blip', 'Noise', 'Injection'], widths=.55,
                    medianprops={'color': '#D55E00'}, flierprops={'markersize': 3})
    axes[1].set(ylabel='Recorded time per case [min]', title='Validated evidence runs')
    fig.tight_layout()
    save(fig, 'burst_numerics_cost')

    # Re-estimate background threshold inside each whole-group bootstrap draw.
    ids = sorted(scores.event.unique()); n = len(ids); rng = np.random.default_rng(2026091411)
    draws = rng.integers(0, n, (2000, n)); counts = np.array([np.bincount(a, minlength=n) for a in draws])
    signal = cases[cases.category == 'inj_ccsn'].set_index('event').loc[ids]
    levels = sorted(signal.target_snr.unique()); records = []
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    for ax, negative, title in zip(axes[:2], ['real_glitch', 'noise'], ['Blip-based threshold', 'Noise-based threshold']):
        for ki, k in enumerate(['logB_SN', 'lnBCR']):
            neg = scores[scores.category == negative].set_index('event').loc[ids, k].to_numpy()
            pos = signal[k].to_numpy(); cut = np.sort(neg)[::-1][int(.1*n)]
            boot_cut = np.sort(neg[draws], axis=1)[:, -(int(.1*n)+1)]
            boot_selected = pos[None, :] > boot_cut[:, None]
            values, lows, highs = [], [], []
            for level in levels:
                mask = signal.target_snr.to_numpy() == level
                val = float(np.mean(pos[mask] > cut))
                den = counts[:, mask].sum(axis=1)
                boot = (counts[:, mask]*boot_selected[:, mask]).sum(axis=1)[den > 0]/den[den > 0]
                lo, hi = np.quantile(boot, [.025, .975])
                values.append(val); lows.append(lo); highs.append(hi)
                records.append(dict(negative=negative, statistic=k, target_snr=level, n=int(mask.sum()),
                                    efficiency=val, ci95=[float(lo), float(hi)], threshold=float(cut), background_selected=int((neg > cut).sum())))
            x = np.array(levels)+(-.12 if ki == 0 else .12)
            ax.plot(x, values, marker='o', ms=4, color=COLORS[k], ls=STYLES[k], label=LABELS[k])
            ax.vlines(x, lows, highs, color=COLORS[k], alpha=.6, lw=1)
        ax.set(title=title, xlabel='Injected network SNR', ylim=(-.03, 1.04), xticks=levels)
    axes[0].set_ylabel('Fraction of injections recovered')
    axes[0].legend(frameon=False, fontsize=8)
    weak = np.minimum(signal.injected_h1, signal.injected_l1)/signal.target_snr
    sc = axes[2].scatter(weak, signal.lnBCR, c=signal.target_snr, cmap='viridis', s=19, alpha=.85, vmin=4, vmax=16)
    axes[2].set(xlabel=r'Weaker detector $\rho_i / \rho_{\rm net}$', ylabel='lnBCR', title='Injected detector balance', xlim=(0, .72))
    fig.colorbar(sc, ax=axes[2], label='Injected network SNR', ticks=levels)
    fig.tight_layout()
    save(fig, 'burst_signal_strength')
    (OUT/'efficiency.json').write_text(json.dumps(records, indent=2)+'\n')

    # Exact table values and bootstrap intervals for the manuscript.
    table = [r'\begin{tabular}{lcc}', r'\hline\hline', r'Statistic & Signal/blip AUC & Signal/background AUC \\', r'\hline']
    for k in network_keys:
        cells = []
        for negative in ['real_glitch', 'noise']:
            m = metrics['curves'][f'pca_{negative}_{k}']; lo, hi = m['ci95']
            cells.append(f"{m['auc']:.3f} [{lo:.3f}, {hi:.3f}]")
        table.append(LABELS[k]+' & '+' & '.join(cells)+r' \\')
    table += [r'\hline\hline', r'\end{tabular}']
    (OUT/'burst_auc_table.tex').write_text('\n'.join(table)+'\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
