"""Train three fixed-architecture seeds on the event-disjoint O3a split."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from starccato_jax.vae.config import Config
from starccato_jax.vae import StarccatoVAE
from starccato_jax.data import TrainValData

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'blip_train_grouped'
SOURCE=OUT/'blip_o3a_grouped.npz'
PLAN={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
      'training_seeds':[0,1,2],'latent_dim':5,'epochs':1000,'batch_size':64,
      'selection':'minimum event-disjoint validation encoder MSE among the three training seeds; no O3b score used',
      'architecture':'unchanged shipped five-dimensional VAE, capacity objective',
      'status':'candidate training; no default artifact replacement'}
(OUT/'training_plan.json').write_text(json.dumps(PLAN,indent=2))
rows=[]
for seed in PLAN['training_seeds']:
    path=OUT/f'vae5_seed{seed}'
    if path.exists():raise RuntimeError(f'Use fresh output; refusing overwrite {path}')
    config=Config(dataset=str(SOURCE),seed=seed,data_seed=0,latent_dim=5,epochs=1000,batch_size=64)
    start=time.perf_counter();print('TRAIN START',seed,flush=True)
    StarccatoVAE.train(str(path),config=config)
    model=StarccatoVAE(str(path));val=np.asarray(config.data.val)
    rec=np.asarray(model.generate(model.encode_mean(jnp.asarray(val))))
    row={'seed':seed,'model_dir':str(path),'model_sha256':hashlib.sha256((path/'model.h5').read_bytes()).hexdigest(),
         'validation_encoder_mse':float(np.mean((rec-val)**2)),'seconds':time.perf_counter()-start,
         'metadata':model._data.artifact_metadata}
    rows.append(row);(OUT/'training_results.json').write_text(json.dumps(rows,indent=2))
    print('TRAIN DONE',seed,row['validation_encoder_mse'],row['seconds'],flush=True)
data=TrainValData.load(source=str(SOURCE));train=np.asarray(data.train,dtype=float);val=np.asarray(data.val,dtype=float)
mean=train.mean(axis=0);_,s,v=np.linalg.svd(train-mean,full_matrices=False)
pc=[]
for rank in [5,8]:
    basis=v[:rank].T*(s[:rank]/np.sqrt(len(train)-1))
    pred=mean+(val-mean)@v[:rank].T@v[:rank]
    path=OUT/f'pca{rank}.npz';np.savez(path,mean=mean,basis=basis)
    pc.append({'rank':rank,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
               'validation_mse':float(np.mean((pred-val)**2))})
best=min(rows,key=lambda r:r['validation_encoder_mse'])
selection={'selected_vae':best,'pca':pc,'rule':PLAN['selection'],'split':data.split_metadata,
           'weights':{'noise':.5,'blip':.25,'independent_ccsn':.25},'production_validated':False}
(OUT/'selection.json').write_text(json.dumps(selection,indent=2))
print('SELECTED',best['seed'],'PCA',pc,flush=True)
