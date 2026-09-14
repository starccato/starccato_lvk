"""Build and verify a portable code/model archive, without a network transfer."""
import hashlib
import importlib.metadata
import json
import tarfile
from pathlib import Path
from roc_campaign import REPO, ROOT, OUT, save


def main():
    files=[]
    for directory in [REPO/'src',REPO/'studies',ROOT/'starccato_jax/src']:
        files.extend(p for p in directory.rglob('*') if p.is_file() and
                     p.suffix in ['.py','.sh','.npz','.h5'] and '__pycache__' not in p.parts)
    files.extend([OUT/'cohort.json',OUT/'protocol.md',
        REPO/'out_weighted_surrogate_comparison/pca_time8.npz',
        REPO/'out_weighted_surrogate_comparison/vae_time_seed1/model.h5',ROOT/'blip_train_grouped/pca8.npz'])
    files=sorted(set(files))
    manifest=dict(destination='/fred/oz303/avajpeyi/results/roc100_20260913/snapshot',
        authorization='User authorized upload and campaign; oz300 inaccessible, using existing oz303 project storage',
        local_versions={p:importlib.metadata.version(p) for p in ['jax','jaxlib','jaxns','numpyro','numpy','scipy']},
        files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    save(OUT/'snapshot_manifest.json',manifest)
    path=OUT/'roc100_snapshot.tar.gz'
    with tarfile.open(path,'w:gz') as tar:
        for p in files+[OUT/'snapshot_manifest.json']:
            tar.add(p,arcname=str(p.relative_to(ROOT)))
    with tarfile.open(path) as tar:
        for name,digest in manifest['files'].items():
            assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest
    save(OUT/'archive.json',dict(path=path.name,bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),files=len(files)))
    print(json.dumps(json.loads((OUT/'archive.json').read_text()),indent=2))


if __name__=='__main__':main()
