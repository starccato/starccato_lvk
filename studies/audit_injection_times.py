"""Check inferred alignment against injected time; no physical labels inferred."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path('out_auto_rounds'); rows = []
plt.rcdefaults(); plt.rcParams.update({'font.size': 10})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout='constrained')
events = ['H1_409', 'L1_781', 'L1_315']
for run, label in [('full_taper04', 'Full'), ('early_taper04', 'Early'), ('split_taper04', 'Split')]:
    directory = out / run
    if not (directory / 'results.json').exists():
        continue
    for row in json.loads((directory / 'results.json').read_text()):
        if row['category'] != 'inj_ccsn':
            continue
        values = []
        for term in row['terms']['signal']:
            filename = directory / f"{row['case']}_signal_{term['seed']}_{term['nlive']}.npz"
            with np.load(filename) as a:
                values.extend((a['t_c'] - term['provenance']['centre']) * 1000)
        q = np.quantile(values, [.05, .5, .95])
        rows.append({'run': run, 'event': row['event']['id'], 'offset_5pct_ms': q[0],
                     'offset_median_ms': q[1], 'offset_95pct_ms': q[2],
                     'true_offset_ms': 0., 'scope': 'Host-centred template alignment relative to injected reference; not a physical bounce-time measurement'})
        if row['event']['id'] in events:
            ax = axes[events.index(row['event']['id'])]
            ax.hist(values, bins=np.linspace(-10, 10, 121), histtype='step', density=True, label=label)
for ax, event in zip(axes, events):
    ax.axvline(0, color='black', ls=':', lw=1, label='Injected reference')
    ax.set(xlabel='Template alignment offset (ms)', ylabel='Posterior density', title=event, xlim=(-10, 10))
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=8)
pd.DataFrame(rows).to_csv(out / 'injection_time_audit.csv', index=False)
fig.savefig(out / 'injection_times.png', dpi=170)
fig.savefig(out / 'injection_times.pdf')
print(pd.DataFrame(rows).drop(columns='scope').to_string(index=False))
