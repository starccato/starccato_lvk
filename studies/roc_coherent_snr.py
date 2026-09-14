"""Recovered PCA-subspace coherent SNR, maximizing a fixed-PSD Gaussian fit.

All nine waveform columns (mean + PCA8) share coefficients across detectors.
Amplitude/shape coefficients, polarization and arrival time are maximized,
without priors. This is a subspace matched-filter baseline, not cWB or lnBCR.
For two nondegenerate antenna responses, every real detector amplitude ratio
is attainable by some polarization plus an overall waveform scale.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import evidence_comparison_models as em
from weighted_surrogate_models import WeightedLinear
from roc_campaign import ROOT, OUT, sha, save


def quadratic(b, gram):
    return np.einsum('...i,ij,...j->...', b, np.linalg.pinv(gram, rcond=1e-10), b)


def run(index, out, angles=512):
    start=time.perf_counter(); plan=json.loads((OUT/'cohort.json').read_text())
    event=plan['events'][index//3]; category=plan['classes'][index%3]; case=event['id']+'_'+category
    path=out/(case+'.json')
    if path.exists():return
    manifest=OUT/'data'/event['id']/'manifest.json'
    spec=plan['models']['pca']; assert sha(ROOT/spec['path'])==spec['sha256']
    em.CASES[case]=(str(manifest.parent.relative_to(ROOT)),category)
    original=em.am.prepare_multi_detector_data
    em.am.prepare_multi_detector_data=lambda *a,**kw:original(*a,**{**kw,'roll_off':.4})
    like,wf,fixed,kw,provenance=em.setup(case,'signal',WeightedLinear(ROOT/spec['path']))
    *_,coeff=em.linear_model(like,wf,fixed,kw)
    antenna=np.array([[float(d.antenna_pattern(fixed['ra'],fixed['dec'],p,like.gmst)['p']) for p in [0,np.pi/4]] for d in like.detectors])
    assert np.linalg.cond(antenna)<1e10,'Degenerate antenna matrix requires a rank-one treatment'
    # Obtain response-free, time-dependent data projections from the validated
    # continuous projection tables. Choose the larger antenna to avoid division
    # near an antenna zero.
    choices=np.argmax(abs(antenna),axis=1); dt=wf.dt/32
    times=np.linspace(kw['tc_centre']-.01,kw['tc_centre']+.01,int(np.ceil(.02/dt))+1)
    bs=[];gs=[]
    for d,j in enumerate(choices):
        psi=j*np.pi/4
        b=np.asarray(jax.jit(jax.vmap(lambda t:coeff(t,psi)[0]))(jnp.asarray(times)))[:,d]/antenna[d,j]
        gram=np.asarray(coeff(times[0],psi)[1])[d]/antenna[d,j]**2
        bs.append(b);gs.append(gram)
    bs=np.asarray(bs);gs=np.asarray(gs)
    single_curves=[quadratic(b,g) for b,g in zip(bs,gs)]
    single_peaks=[int(np.argmax(v)) for v in single_curves]
    single_squared=[float(v[i]) for v,i in zip(single_curves,single_peaks)]
    incoherent_squared=sum(float(np.max(quadratic(b,g))) for b,g in zip(bs,gs))
    best=(-np.inf,None,None)
    for beta in np.linspace(0,np.pi,angles,endpoint=False):
        weights=np.array([np.cos(beta),np.sin(beta)])
        b=np.einsum('d,dti->ti',weights,bs);g=np.einsum('d,dij->ij',weights**2,gs)
        values=quadratic(b,g); ti=int(np.argmax(values)); candidate=float(values[ti])
        if candidate>best[0]:best=(candidate,float(beta),ti)
    rho2,beta,ti=best
    assert rho2<=incoherent_squared+1e-5*max(1,incoherent_squared)
    # Verify the winning score with direct frequency-domain detector responses.
    v=np.linalg.solve(antenna,np.array([np.cos(beta),np.sin(beta)]))
    psi=float(.5*np.arctan2(v[1],v[0])%np.pi)
    freq=np.asarray(like.frequencies); n=2*(len(freq)-1); df=freq[1]-freq[0]
    core=np.column_stack([wf.model.mean,wf.model.basis])*wf.strain_scale
    padded=np.zeros((n,core.shape[1])); i=(n-len(core))//2;padded[i:i+len(core)]=core
    if wf._window_jnp is not None:padded*=np.asarray(wf._window_jnp)[:,None]
    h=np.fft.rfft(padded,axis=0)*wf.dt; btotal=np.zeros(core.shape[1]);ctotal=np.zeros((core.shape[1],core.shape[1]))
    params={**fixed,'t_c':times[ti],'psi':psi,'trigger_time':like.trigger_time,'gmst':like.gmst}
    single_errors={}
    for di,(d,band) in enumerate(zip(like.detectors,like.bands)):
        hs=np.column_stack([np.asarray(band.response(d,{'p':jnp.asarray(h[:,k]),'c':jnp.zeros(h.shape[0],dtype=jnp.complex128)},params)) for k in range(h.shape[1])])
        btotal+=4*df*np.real(hs.conj().T@(np.asarray(band.fd_data)/np.asarray(band.psd)))
        ctotal+=4*df*np.real(hs.conj().T@(hs/np.asarray(band.psd)[:,None]))
        local_params={**params,'t_c':float(times[single_peaks[di]]),'psi':float(choices[di]*np.pi/4)}
        local_h=np.column_stack([np.asarray(band.response(d,{'p':jnp.asarray(h[:,k]),'c':jnp.zeros(h.shape[0],dtype=jnp.complex128)},local_params)) for k in range(h.shape[1])])
        local_b=4*df*np.real(local_h.conj().T@(np.asarray(band.fd_data)/np.asarray(band.psd)))
        local_g=4*df*np.real(local_h.conj().T@(local_h/np.asarray(band.psd)[:,None]))
        single_errors[d.name]=abs(np.sqrt(max(0,float(quadratic(local_b,local_g))))-np.sqrt(max(0,single_squared[di])))
        assert single_errors[d.name]<.01,(d.name,single_errors[d.name])
    direct=float(quadratic(btotal,ctotal)); error=abs(np.sqrt(max(0,direct))-np.sqrt(max(0,rho2)))
    assert error<.01,(error,rho2,direct)
    save(path,dict(case=case,event=event['id'],category=category,coherent_snr=float(np.sqrt(max(0,rho2))),
        incoherent_subspace_snr=float(np.sqrt(max(0,incoherent_squared))),direct_snr_error=error,
        single_detector_snr={d.name:float(np.sqrt(max(0,single_squared[i]))) for i,d in enumerate(like.detectors)},
        single_detector_direct_snr_error=single_errors,
        t_c=float(times[ti]),psi=psi,seconds=time.perf_counter()-start,angles=angles,time_points=len(times),
        waveform_rank=core.shape[1],antenna_condition=float(np.linalg.cond(antenna)),provenance=provenance,
        scope='PCA-subspace maximized coherent matched-filter SNR with fixed off-source PSD; no coefficient/amplitude priors or noise-scale marginalization; not cWB'))
    print(case,np.sqrt(rho2),'audit',error,'seconds',time.perf_counter()-start,flush=True)
    em.am.prepare_multi_detector_data=original


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',type=int,required=True);p.add_argument('--outdir',type=Path,required=True);p.add_argument('--angles',type=int,default=512);p.add_argument('--group',action='store_true')
    a=p.parse_args()
    for index in ([3*a.index+j for j in range(3)] if a.group else [a.index]):
        run(index,a.outdir,a.angles);jax.clear_caches()
