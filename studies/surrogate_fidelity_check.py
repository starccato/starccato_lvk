"""Shipped VAE5 versus training-only PCA5/PCA8: reconstruction and O3b data fits.

Validation rows were used in training checkpoint selection, so they are a
validation diagnostic, not a fresh test set. Blip sign-pair leakage is audited.
O3b fits use observed noisy cores without PCA denoising: fitting factors are
representation diagnostics, not classification rates or noise-free mismatches.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import h5py
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from starccato_jax.data import TrainValData
from starccato_jax.vae.core.io import array_sha256
from starccato_lvk.analysis.model_registry import resolve_model
from blip_core_extract import whiten_bundle, locate_peak, peak_to_floor, extract_core, unwhiten
from evidence_comparison_models import WORKSPACE, sha


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def stats(x):
    x=np.asarray(x)
    return {'n':len(x),'mean':float(x.mean()),'median':float(np.median(x)), 'q10':float(np.quantile(x,.1)), 'q90':float(np.quantile(x,.9))}


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def optimize(fun,starts,args,maxiter=180):
    best=None; diagnostics=[]
    for z in starts:
        def objective(v):
            value,grad=fun(jnp.asarray(v),*args)
            return float(value),np.asarray(grad,dtype=float)
        initial=objective(z)[0]
        fit=minimize(objective,np.asarray(z,dtype=float),method='L-BFGS-B',jac=True,
                     options={'maxiter':maxiter,'ftol':1e-11,'gtol':1e-7,'maxls':35})
        if not np.isfinite(fit.fun):raise RuntimeError('nonfinite optimization')
        candidate={'x':fit.x if fit.fun<=initial else z,'loss':min(float(fit.fun),initial),
                   'success':bool(fit.success),'message':str(fit.message),'nit':int(fit.nit)}
        diagnostics.append({k:v for k,v in candidate.items() if k!='x'})
        if best is None or candidate['loss']<best['loss']:best=candidate
    return best,diagnostics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir',type=Path,required=True)
    p.add_argument('--skip-real',action='store_true')
    p.add_argument('--families', nargs='+', choices=['ccsne','blip'], default=['ccsne','blip'])
    p.add_argument('--blip-model', default='blip_o3_pca8')
    p.add_argument('--blip-source', default=str(WORKSPACE/'blip_train_o3a/blip_o3a_real.npz'))
    args=p.parse_args();args.outdir.mkdir(parents=True,exist_ok=False)
    models={f:resolve_model('ccsne' if f=='ccsne' else args.blip_model) for f in args.families}
    datasets={};pcas={};metadata={};summary={};validation_rows=[];predictions={}
    for family,vae in models.items():
        source='ccsne' if family=='ccsne' else args.blip_source
        data=TrainValData.load(source=source,seed=0);train=np.asarray(data.train,dtype=float);val=np.asarray(data.val,dtype=float)
        datasets[family]=(train,val)
        mean=train.mean(axis=0);_,s,v=np.linalg.svd(train-mean,full_matrices=False)
        pcas[family]=(mean,v)
        with h5py.File(Path(vae.model_dir)/'model.h5') as h: embedded=json.loads(h['artifact_metadata'][()])
        matches={}
        for key,x in [('train',train),('validation',val)]:
            matches[key]={str(dtype):array_sha256(x.astype(dtype))==embedded['training_data'][key+'_sha256'] for dtype in [np.float32,np.float64]}
        metadata[family]={'source':source,'train_n':len(train),'validation_n':len(val),'vae_latent_dim':vae.latent_dim,
                          'model_path':str(Path(vae.model_dir)/'model.h5'),'model_sha256':sha(Path(vae.model_dir)/'model.h5'),
                          'embedded':embedded,'split_hash_matches':matches,'pca_explained_variance':{str(k):float(np.sum(s[:k]**2)/np.sum(s**2)) for k in [5,8]},
                          'split_note':'Historical seed-0 row split; validation used to choose training checkpoint.'}
        if not all(any(v.values()) for v in matches.values()):
            # JAX precision changes can move the final rounding by an ulp.
            metadata[family]['split_hash_warning']='Exact artifact hashes not reproduced by current preprocessing; shapes/source/split match, byte-level identity unverified.'
        leakage=np.zeros(len(val),dtype=bool)
        if family=='blip' and data.split_metadata is not None:
            split=data.split_metadata
            train_ids=set(split['train_event_ids']);val_ids=set(split['validation_event_ids'])
            assert not train_ids & val_ids
            metadata[family]['split_note']='Fixed physical-event split before learned denoising and sign augmentation; validation selects the checkpoint.'
            metadata[family]['polarity_leakage']={'validation_rows_with_training_sign_twin':0,
                'validation_rows':len(val),'validation_unique_events':len(val_ids),
                'validation_events_absent_from_training':len(val_ids),
                'denoising_note':split['preprocessing']}
        elif family=='blip':
            raw=np.load(source)['data'];assert len(raw)%2==0
            assert np.max(np.abs(raw[::2]+raw[1::2]))<1e-12
            perm=np.arange(len(raw));np.random.RandomState(0).shuffle(perm)
            groups=perm//2; training_groups=set(groups[:len(train)])
            leakage=np.array([g in training_groups for g in groups[len(train):]])
            metadata[family]['polarity_leakage']={'total_physical_events':len(raw)//2,
                'validation_rows_with_training_sign_twin':int(leakage.sum()), 'validation_rows':len(val),
                'validation_unique_events':len(set(groups[len(train):])), 'validation_events_absent_from_training':len(set(groups[len(train):])-training_groups),
                'denoising_note':'build_blip_training_set.py fits its PCA denoiser on all retained events before sign augmentation and row split.'}
        enc=jax.jit(vae.encode_mean);generate=jax.jit(vae.generate)
        zenc=np.asarray(enc(jnp.asarray(val)));rec=np.asarray(generate(jnp.asarray(zenc)))
        model_predictions={'vae_encoder':rec}
        for k in [5,8]:model_predictions['pca'+str(k)]=mean+(val-mean)@v[:k].T@v[:k]
        def loss(z,x):return jnp.mean((vae.generate(z[None,:])[0]-x)**2)
        objective=jax.jit(jax.value_and_grad(loss))
        fitted=[];details=[];start=time.perf_counter()
        for i,x in enumerate(val):
            best,diag=optimize(objective,[zenc[i],np.zeros(vae.latent_dim)],(jnp.asarray(x),))
            fitted.append(np.asarray(generate(jnp.asarray(best['x'])[None,:]))[0]);details.append(diag)
            if i%100==0:print('VALIDATION',family,i,len(val),flush=True)
        model_predictions['vae_refit']=np.asarray(fitted)
        for method,pred in model_predictions.items():
            mse=np.mean((val-pred)**2,axis=1)
            overlap=np.abs(np.sum(val*pred,axis=1))/np.sqrt(np.sum(val**2,axis=1)*np.sum(pred**2,axis=1))
            assert np.all(np.isfinite(mse)) and np.all(overlap<=1+1e-10)
            summary[family+'_'+method]={'mse':stats(mse),'absolute_overlap':stats(overlap)}
            for i in range(len(val)):
                validation_rows.append({'family':family,'validation_row':i,'method':method,'mse':float(mse[i]),
                                        'absolute_overlap':float(overlap[i]),'training_sign_twin':bool(leakage[i])})
            predictions[family+'_'+method]=pred
        assert np.max(np.mean((val-model_predictions['vae_refit'])**2,axis=1)-np.mean((val-rec)**2,axis=1))<1e-7
        predictions[family+'_truth']=val
        metadata[family]['refit_seconds']=time.perf_counter()-start
        (args.outdir/(family+'_optimizer.json')).write_text(json.dumps(details,indent=2))
        print('VALIDATION SUMMARY',family,{k:v for k,v in summary.items() if k.startswith(family)},flush=True)
    (args.outdir/'model_provenance.json').write_text(json.dumps(metadata,indent=2))
    (args.outdir/'validation_summary.json').write_text(json.dumps(summary,indent=2))
    write_csv(args.outdir/'validation_rows.csv',validation_rows)
    np.savez_compressed(args.outdir/'validation_reconstructions.npz',**predictions)
    if args.skip_real:return

    # Full available stratified O3b cohort, deduplicated by detector and exact GPS.
    events=[];seen=set();duplicate_rows=[]
    for ifo in ['H1','L1']:
        manifest=WORKSPACE/f'blip_stratified/{ifo}_O3b/sample_manifest.json'
        for entry in json.loads(manifest.read_text()):
            key=(ifo,entry['gps'])
            if key in seen:duplicate_rows.append({**entry,'ifo':ifo});continue
            seen.add(key)
            path=(Path.cwd()/entry['bundle']).resolve()
            if not path.is_file():raise FileNotFoundError(path)
            events.append({**entry,'ifo':ifo,'bundle':str(path),'manifest':str(manifest),'bundle_sha256':sha(path)})
    cohort={'events':events,'duplicate_rows_removed':duplicate_rows,
            'selection':'All locally available frequency-stratified O3b sample manifests, exact GPS dedup per detector, no cut on fit outcome',
            'interpretation':'Noisy data-core fitting factors; not true-signal matches or false-positive rates.',
            'fit':'Own-PSD weighted 512-sample core FFT (8 Hz spacing), 300-800 Hz; free signed amplitude and time shift +/-10 ms; no PCA denoising of targets.'}
    (args.outdir/'o3b_cohort.json').write_text(json.dumps(cohort,indent=2))
    freq=np.fft.rfftfreq(512,1/4096);keep=(freq>=300)&(freq<=800);freq=freq[keep]
    objectives={};encoders={};basis_spectra={}
    for family,vae in models.items():
        encoders[family]=jax.jit(vae.encode_mean)
        # Bind the decoder explicitly; loop-closure late binding would otherwise compare both to the same model.
        def factory(decoder):
            def objective(v,xspec,weight):
                h=jnp.fft.rfft(decoder.generate(v[:-1][None,:])[0])[keep]*jnp.exp(-2j*jnp.pi*jnp.asarray(freq)*v[-1]*.001)
                dot=jnp.real(jnp.vdot(h*weight,xspec));norm=jnp.real(jnp.vdot(h*weight,h))
                dd=jnp.real(jnp.vdot(xspec*weight,xspec))
                return 1-dot**2/jnp.maximum(norm*dd,1e-30)
            return jax.jit(jax.value_and_grad(objective))
        objectives[family]=factory(vae)
        mean,v=pcas[family]
        for rank in [5,8]:basis_spectra[(family,rank)]=np.fft.rfft(np.vstack([mean,v[:rank]]),axis=1)[:,keep].T
    real_rows=[];failures=[];real_predictions={};rng=np.random.default_rng(751234)
    # Fixed time grid for linear fits; VAE uses continuous bounded time in its optimizer.
    shifts=np.linspace(-10,10,81)
    for ei,event in enumerate(events):
        print('REAL',ei,len(events),event['ifo'],event['catalog_row'],flush=True)
        try:
            seg=whiten_bundle(Path(event['bundle']),event['ifo'],flow=300,fmax=800)
            pk=locate_peak(seg);ptf=peak_to_floor(seg,pk)
            core_wh=extract_core(seg,pk,sign_align=False)
            raw=unwhiten(core_wh,seg,pk)[pk-256:pk+256]
            x=(raw-raw.mean())/raw.std();spec=np.fft.rfft(x)[keep]
            fullfreq=np.fft.rfftfreq(seg.n,seg.dt);finite=np.isfinite(seg.psd)&(seg.psd>0)
            psd=np.interp(freq,fullfreq[finite],seg.psd[finite]);weight=1/psd;weight/=weight.mean()
            dd=np.real(np.vdot(spec*weight,spec))
            for family,vae in models.items():
                starts=[np.r_[np.asarray(encoders[family](jnp.asarray(sign*x)[None,:]))[0],0.] for sign in [1,-1]]
                starts.extend([np.r_[np.zeros(vae.latent_dim),0.],np.r_[rng.normal(size=vae.latent_dim),0.]])
                best=None;diags=[]
                for start in starts:
                    def objective(z):
                        value,gradient=objectives[family](jnp.asarray(z),jnp.asarray(spec),jnp.asarray(weight))
                        return float(value),np.asarray(gradient,dtype=float)
                    fit=minimize(objective,start,method='L-BFGS-B',jac=True,bounds=[(None,None)]*vae.latent_dim+[(-10,10)],
                                 options={'maxiter':220,'ftol':1e-11,'gtol':1e-7,'maxls':35})
                    initial=objective(start)[0]
                    val=min(float(fit.fun),initial)
                    diags.append({'loss':val,'success':bool(fit.success),'nit':int(fit.nit)})
                    if best is None or val<best[0]:best=(val,fit.x if fit.fun<=initial else start)
                real_rows.append({'ifo':event['ifo'],'gps':event['gps'],'catalog_row':event['catalog_row'],
                    'catalog_snr':event['snr'],'peak_frequency':event['peak_frequency'],'peak_to_floor':ptf,'family':family,'method':'vae5_refit',
                    'fitting_factor':float(np.sqrt(max(0,1-best[0]))),'time_shift_ms':float(best[1][-1]),
                    'optimizer_any_success':any(d['success'] for d in diags), 'optimizer_best_success':diags[np.argmin([d['loss'] for d in diags])]['success']})
                for rank in [5,8]:
                    h=basis_spectra[(family,rank)];bestpc=(-np.inf,0.)
                    for shift in shifts:
                        phase=np.exp(-2j*np.pi*freq*shift*.001);hm=h*phase[:,None]
                        a=np.vstack([np.real(hm)*np.sqrt(weight)[:,None],np.imag(hm)*np.sqrt(weight)[:,None]])
                        b=np.r_[np.real(spec)*np.sqrt(weight),np.imag(spec)*np.sqrt(weight)]
                        coeff=np.linalg.lstsq(a,b,rcond=1e-10)[0];res=b-a@coeff
                        ff=np.sqrt(max(0,1-np.dot(res,res)/dd))
                        if ff>bestpc[0]:bestpc=(ff,shift)
                    real_rows.append({**{k:v for k,v in real_rows[-1].items() if k not in ['method','fitting_factor','time_shift_ms','optimizer_any_success','optimizer_best_success']},
                                      'method':'pca'+str(rank),'fitting_factor':float(bestpc[0]),'time_shift_ms':float(bestpc[1]),'optimizer_any_success':True,'optimizer_best_success':True})
            real_predictions[f"{event['ifo']}_{event['catalog_row']}_observed_core"]=x
        except Exception as exc:
            failures.append({'event':event,'error':repr(exc)});print('REAL FAILED',repr(exc),flush=True)
        if real_rows:write_csv(args.outdir/'o3b_fits.csv',real_rows)
        (args.outdir/'o3b_failures.json').write_text(json.dumps(failures,indent=2))
    np.savez_compressed(args.outdir/'o3b_observed_cores.npz',**real_predictions)
    totals={}
    for family in models:
        for method in ['vae5_refit','pca5','pca8']:
            rr=[r for r in real_rows if r['family']==family and r['method']==method]
            for subset,selected in [('all',rr),('peak_to_floor_ge10',[r for r in rr if r['peak_to_floor']>=10])]:
                if selected:totals[family+'_'+method+'_'+subset]=stats([r['fitting_factor'] for r in selected])
    (args.outdir/'o3b_summary.json').write_text(json.dumps(totals,indent=2))
    print('REAL SUMMARY',json.dumps(totals),flush=True)

if __name__=='__main__':main()
