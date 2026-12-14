"""Verify and publish one immutable completed STARCCATO case from node scratch."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
import tempfile

KINDS = ('pca', 'vae')
TERMS = {'signal', 'glitch_h1', 'glitch_l1', 'independent_ccsn_h1', 'independent_ccsn_l1'}

def digest(stream):
    h = hashlib.sha256()
    for data in iter(lambda: stream.read(1024*1024), b''):
        h.update(data)
    return h.hexdigest()

def file_digest(path):
    with path.open('rb') as f:
        return digest(f)

def allowed(name, case):
    p = Path(name).parts
    return (name in {f'results/{case}.json', 'case.log'} or
            len(p)==4 and p[0]=='checkpoints' and p[1] in KINDS and p[2]==case
            and re.fullmatch(r'[\w-]+\.(?:json|npz)',p[3]) is not None)

def complete(row,case):
    assert row['case']==case
    assert set(row['scores'])=={f'{a}-{b}' for a in KINDS for b in KINDS}
    assert all(math.isfinite(v) for v in row['scores'].values())
    assert set(row['terms'])==set(KINDS)
    for kind in KINDS:
        assert set(row['terms'][kind])==TERMS
        for pair in row['terms'][kind].values():
            assert len(pair)==2 and all(x['valid'] and math.isfinite(x['logZ']) for x in pair)

def inspect(archive,case,seal,out=None):
    with tarfile.open(archive,'r:') as t:
        items=t.getmembers()
        names={m.name for m in items}
        assert len(items)==len(names) and all(m.isfile() for m in items)
        man=json.load(t.extractfile('case-manifest.json'))
        assert man['case']==case and man['run_seal']==seal
        manifest=man['files']
        assert names==set(manifest)|{'case-manifest.json'}
        assert all(allowed(n,case) for n in manifest)
        row=json.load(t.extractfile(f'results/{case}.json'))
        complete(row,case)
        for n, sha in manifest.items():
            with t.extractfile(n) as f:
                assert digest(f)==sha,n
        for kind in KINDS:
            p=f'checkpoints/{kind}/{case}/'
            assert sum(n.startswith(p) and n.endswith('.json') for n in names)>=10
            assert sum(n.startswith(p) and n.endswith('.npz') for n in names)>=10
        if out is not None:
            out.mkdir(parents=True,exist_ok=False)
            for n in manifest:
                p=out/n
                p.parent.mkdir(parents=True,exist_ok=True)
                with t.extractfile(n) as f, p.open('xb') as w:
                    while b:=f.read(1024*1024): w.write(b)
    return man

def atomically_link(temp,path):
    try:
        os.link(temp,path)
    except FileExistsError:
        pass

def write_receipt(path,row):
    fd,tmp=tempfile.mkstemp(prefix=f'.{path.name}.',suffix='.partial',dir=path.parent)
    tmp=Path(tmp)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(row,f,sort_keys=True); f.write('\n')
            f.flush(); os.fsync(f.fileno())
        atomically_link(tmp,path)
        assert json.loads(path.read_text())==row
    finally:
        tmp.unlink()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('check','publish','unpack'))
    ap.add_argument('--shared',type=Path,required=True)
    ap.add_argument('--scratch',type=Path)
    ap.add_argument('--case',required=True)
    q=ap.parse_args()
    assert re.fullmatch(r'[\w-]+',q.case)
    seal=file_digest(q.shared/'launch-ready.json')
    shared=q.shared/'case-archives'
    shared.mkdir(exist_ok=True)
    archive=shared/f'{q.case}.tar'
    receipt=shared/f'{q.case}.json'
    if not archive.exists():
        if receipt.exists():
            raise RuntimeError('Receipt exists without its archive')
        if q.action=='check':
            return 3
        if q.action!='publish':
            raise FileNotFoundError(archive)
        members=[q.scratch/f'results/{q.case}.json', q.scratch/'case.log']
        for k in KINDS:
            members.extend(sorted((q.scratch/'checkpoints'/k/q.case).iterdir()))
        assert all(f.is_file() and not f.is_symlink() for f in members)
        files={str(f.relative_to(q.scratch)):file_digest(f) for f in members}
        assert all(allowed(n,q.case) for n in files)
        man=json.dumps(dict(case=q.case, run_seal=seal,files=files),sort_keys=True).encode()
        fd,tmp=tempfile.mkstemp(prefix=f'.{q.case}.',suffix='.partial',dir=shared)
        tmp=Path(tmp)
        try:
            with os.fdopen(fd,'wb') as f:
                with tarfile.open(fileobj=f,mode='w:',format=tarfile.PAX_FORMAT) as t:
                    for n in files:
                        t.add(q.scratch/n,arcname=n,recursive=False)
                    m=tarfile.TarInfo('case-manifest.json')
                    m.size=len(man)
                    t.addfile(m,io.BytesIO(man))
                f.flush(); os.fsync(f.fileno())
            inspect(tmp,q.case,seal)
            atomically_link(tmp,archive)
        finally:
            tmp.unlink()
    if receipt.exists():
        recorded=json.loads(receipt.read_text())
        assert recorded['sha256']==file_digest(archive),'Published archive changed'
    m=inspect(archive,q.case,seal,q.scratch if q.action=='unpack' else None)
    row=dict(case=q.case, run_seal=seal, sha256=file_digest(archive),
             archive_bytes=archive.stat().st_size, files=len(m['files']))
    write_receipt(receipt,row)  # Recovers interruption after archive commit.
    print(json.dumps(row))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
