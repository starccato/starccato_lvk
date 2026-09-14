"""Reference-time recovery of the hard injection, retaining individual seeds."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('out_weighted_surrogate_comparison')
rows=[]
for label,directory in [('PCA8 time','ranking_time'),('PCA8 weighted','ranking_weighted'),('VAE5 time','vae_ranking_time'),('VAE5 weighted','vae_ranking_weighted')]:
 path=ROOT/directory
 result=json.loads((path/'L1_781_inj_ccsn.json').read_text())
 for term in result['terms']['signal']:
  seed=term['seed']; files=list(path.glob(f'L1_781_inj_ccsn_signal_{seed}*.npz'));assert len(files)==1
  with np.load(files[0]) as a:
   offset=1000*(a['t_c']-term['provenance']['centre'])
   q=np.quantile(offset,[.05,.5,.95])
   latent=[name for name in a.files if name.startswith('z_')]
   norm=np.linalg.norm(np.column_stack([a[k] for k in latent]),axis=1) if latent else None
   rows.append({'model':label,'seed':seed,'logZ':term['logZ'],'error':term['error'],
                'time_p05_ms':q[0],'time_median_ms':q[1],'time_p95_ms':q[2],
                'fraction_offset_above_6ms':np.mean(offset>6),
                'latent_norm_median':np.median(norm) if norm is not None else None,
                'latent_norm_p95':np.quantile(norm,.95) if norm is not None else None})
pd.DataFrame(rows).to_csv(ROOT/'hard_injection_posteriors.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
