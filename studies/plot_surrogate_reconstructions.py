"""Matched waveform reconstructions, with full and analysis-band views."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from starccato_jax.data import TrainValData
from starccato_jax.vae import StarccatoVAE
from weighted_surrogate_models import WeightedLinear

root=Path('out_weighted_surrogate_comparison')
x=np.asarray(TrainValData.load(source='ccsne',seed=0).val)
selection=json.loads((root/'selection.json').read_text())
metric=np.load(root/'metric.npz')['metric']
indices=[21,160,248]
t=(np.arange(512)-256)/4096*1000
n=16384;start=(n-512)//2;freq=np.fft.rfftfreq(n,1/4096)
def in_band(a):
 padded=np.pad(a,((0,0),(start,n-start-512)))
 h=np.fft.rfft(padded,axis=1);h[:,(freq<300)|(freq>800)]=0
 return np.fft.irfft(h,n=n,axis=1)[:,start:start+512]
plt.rcdefaults();plt.rcParams.update({'font.size':10})
for objective in ['time','weighted']:
 vae=StarccatoVAE(selection[objective]['path']);pc=WeightedLinear(root/f'pca_{objective}8.npz')
 target=x[indices]
 vm=np.asarray(vae.generate(vae.encode_mean(jnp.asarray(target))))
 m=np.eye(512)/512 if objective=='time' else metric
 z=(target-pc.mean)@m@pc.basis@np.linalg.inv(pc.basis.T@m@pc.basis)
 pm=pc.mean+z@pc.basis.T
 fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained',sharex=True)
 for row,index in enumerate(indices):
  for col,values in enumerate([(target,pm,vm),tuple(in_band(a) for a in (target,pm,vm))]):
   ax=axes[row,col]
   for a,label,color,style in zip(values,['Catalogue waveform','PCA8','VAE5'],['black','#2878b5','#e07822'],['-','--',':']):
    ax.plot(t,a[row],color=color,ls=style,lw=1.3,label=label)
   ax.axvline(0,color='.7',lw=.6);ax.spines[['top','right']].set_visible(False)
   ax.set_xlim(-25,60)
   if col==0:ax.set_ylabel(f'Example {index}\nStandardized strain')
   if row==0:ax.set_title('Full waveform' if col==0 else '300–800 Hz component')
   if row==2:ax.set_xlabel('Time from stored reference (ms)')
  mse_pc=np.mean((target[row]-pm[row])**2);mse_vae=np.mean((target[row]-vm[row])**2)
  axes[row,0].set_title(('Full waveform\n' if row==0 else '')+f'Full-window MSE: PCA {mse_pc:.3f}; VAE {mse_vae:.3f}',fontsize=10)
 axes[0,1].legend(loc='upper right',fontsize=9)
 fig.suptitle(('Time-domain' if objective=='time' else 'Likelihood-band-weighted')+' training: identical held-out examples',fontsize=14)
 fig.savefig(root/f'reconstructions_{objective}.png',dpi=160)
 fig.savefig(root/f'reconstructions_{objective}.pdf')
 plt.close(fig)
(root/'reconstruction_figure_notes.json').write_text(json.dumps({'indices':indices,'selection':'previously examined examples representing differing early/late structure; illustrative, not a random performance sample','vae':'encoder mean; no latent refit or time shift','pca':'projection under its own training metric; no time shift','display_band':'zero-padded Fourier filter, 300–800 Hz; not PSD whitening','full_mse':'computed over all 512 samples, plotted time axis cropped to -25 to +60ms','source_time':'stored alignment reference, not verified physical bounce metadata'},indent=2))
