"""Check noiseless intrinsic overlap of actual NS posterior waveform draws."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import jax.numpy as jnp
from starccato_jax.data import TrainValData
from starccato_jax.vae import StarccatoVAE
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data
root=Path('out_weighted_surrogate_comparison')
m=json.loads(Path('out_frozen_paired_coherence/data/L1_781/manifest.json').read_text())
x=np.asarray(TrainValData.load(source='ccsne',seed=0).val)[m['injection']['validation_index']]
prep=prepare_multi_detector_data(['H1','L1'],bundle_paths=m['bundles']['noise'],flow=300,fmax=800,roll_off=.4)
n=len(prep.window);freq=np.fft.rfftfreq(n,1/4096);weight=np.zeros_like(freq)
for det in prep.detectors:
 f=float(det.antenna_pattern(m['sky']['ra'],m['sky']['dec'],m['sky']['psi'],prep.gmst)['p'])
 weight+=f*f/np.asarray(prep.detector_data[det.name].psd_likelihood)
keep=weight>0;weight=weight[keep];weight/=weight.mean();freq=freq[keep]
target=np.fft.rfft(x,n=n)[keep];norm=np.sum(abs(target)**2*weight)
selection=json.loads((root/'selection.json').read_text());rows=[]
for objective in ['time','weighted']:
 model=StarccatoVAE(selection[objective]['path']);folder=root/f'vae_ranking_{objective}'
 results=json.loads((folder/'L1_781_inj_ccsn.json').read_text())
 for r in results['terms']['signal']:
  with np.load(folder/f"L1_781_inj_ccsn_signal_{r['seed']}.npz") as a:
   z=np.column_stack([a[f'z_{i}'] for i in range(5)]);t=a['t_c']-r['provenance']['centre']
  overlap=[]
  for i in range(0,len(z),64):
   core=np.asarray(model.generate(jnp.asarray(z[i:i+64])))
   h=np.fft.rfft(core,n=n,axis=1)[:,keep]*np.exp(-2j*np.pi*t[i:i+64,None]*freq)
   dot=np.sum(np.conj(target)[None,:]*h*weight,axis=1).real
   hh=np.sum(abs(h)**2*weight,axis=1)
   overlap.extend(abs(dot)/np.sqrt(norm*hh))
  overlap=np.asarray(overlap);best=int(overlap.argmax())
  rows.append({'objective':objective,'seed':r['seed'],'median_intrinsic_band_overlap':float(np.median(overlap)),
               'best_draw_intrinsic_band_overlap':float(overlap[best]),'best_draw_offset_ms':float(t[best]*1000),
               'best_draw_latent_norm':float(np.linalg.norm(z[best])),
               'scope':'noiseless source-shape diagnostic weighted by true injected detector responses; not a network likelihood or certified optimum'})
pd.DataFrame(rows).to_csv(root/'posterior_shape_check.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
