"""Frozen, score-independent BayesWave pilot on the existing ROC inputs.

This is a native elliptical-polarization BayesWave baseline: known sky, free
psi/ellipticity, wavelet morphology and BayesLine PSD. It is not the CCSN prior
or the extended per-detector Starccato BCR. Short smoke runs are not evidence
validation. All completed runs retain their raw diagnostics in verified tars.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time

CLASSES = ('real_glitch', 'noise', 'inj_ccsn')
SEEDS = (11, 22, 33)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def freeze(root, snapshot):
    cohort_path = snapshot / 'starccato_lvk/out_roc_100/cohort.json'
    cohort = json.loads(cohort_path.read_text())
    chosen = []
    # Frozen order only; never read any ranking/evidence result.
    for host in ('H1', 'L1'):
        for snr in (8, 12, 16, 24, 32):
            candidates = [e for e in cohort['events'] if e['host'] == host and e['target_network_snr'] == snr]
            event = next(e for e in candidates if (snapshot / 'starccato_lvk/out_roc_100/data' / e['id'] / 'manifest.json').is_file())
            original = snapshot / 'starccato_lvk/out_roc_100/data' / event['id'] / 'manifest.json'
            manifest = json.loads(original.read_text())
            for paths in manifest['bundles'].values():
                for ifo, rel in paths.items():
                    path = snapshot / rel
                    assert sha(path) == manifest['bundle_sha256'][rel], path
                    paths[ifo] = str(path)
            manifest['detectors'] = ['H1', 'L1']
            manifest['band'] = [300., 800.]
            manifest['snr'].update(noise=0., real_glitch=event['catalog_snr'])
            manifest['snr_semantics'] = {'real_glitch': 'catalogue SNR, not measured analysis-band network SNR', 'inj_ccsn': 'injected analysis-band network SNR'}
            manifest['original_manifest'] = str(original)
            manifest['original_manifest_sha256'] = sha(original)
            target = root / 'manifests' / (event['id'] + '.json')
            save(target, manifest)
            chosen.append(dict(id=event['id'], host=host, target_network_snr=snr, manifest=str(target), manifest_sha256=sha(target)))
    tasks = [dict(event=e['id'], manifest=e['manifest'], cls=c, seed=s) for e in chosen for c in CLASSES for s in SEEDS]
    protocol = dict(cohort_sha256=sha(cohort_path), selection='First prepared event in frozen order per host x injected SNR; no ranking information', events=chosen, tasks=tasks,
        production=dict(iterations=4000000, burnin=400000, chains=40, threads=8),
        input=dict(sample_rate=4096, duration=4, likelihood_band=[300,1024], wavelet_band=[300,800], padding=.4, offsource_seconds=64),
        comparison_scope='Native elliptical BayesWave with fixed sky, unknown psi and ellipticity, broad wavelet-time prior, BayesLine PSD and 300-1024 Hz likelihood (wavelets 300-800 Hz). Different priors, noise model and upper likelihood cutoff from Starccato; ranking benchmark, not identical evidence.',
        convergence='All attempted runs retained. Three-seed logZ and log-odds spread, reported TI errors and temperature/likelihood diagnostics required. No full-cohort expansion before review; passing a gross 100-nat error check is not convergence.')
    save(root / 'pilot.json', protocol)
    print(json.dumps(dict(groups=len(chosen), cases=len(chosen)*3, realizations=len(tasks), sha256=sha(root/'pilot.json')), indent=2))


def scoped_command(original):
    def build(*args, **kwargs):
        cmd = original(*args, **kwargs)
        # Native BayesLine aborts its radix-2 FFT at fhigh=800. Use a
        # power-of-two upper bound; keep wavelet priors limited to 800 Hz.
        # This wider noise-analysis band is recorded as a comparator difference.
        for ifo in ('H1', 'L1'):
            cmd[cmd.index('--' + ifo + '-fhigh') + 1] = '1024.0'
        cmd += ['--padding', '0.4']
        return cmd
    return build


def archive_completed(out):
    """Archive exact raw files with byte-hash verification before own cleanup."""
    keep = {'result.json', 'run_metadata.json', 'pilot_status.json', 'archive_manifest.json', 'raw_outputs.tar', 'evidence.dat', 'frame_audit.json'}
    paths = sorted(p for p in out.rglob('*') if p.is_file() and p.parts[len(out.parts)] not in keep)
    hashes = {str(p.relative_to(out)): sha(p) for p in paths}
    archive = out / 'raw_outputs.tar'
    temp = out / 'raw_outputs.tar.tmp'
    with tarfile.open(temp, 'w') as tf:
        for p in paths:
            tf.add(p, arcname=str(p.relative_to(out)), recursive=False)
    with tarfile.open(temp) as tf:
        assert set(tf.getnames()) == set(hashes)
        for name, expected in hashes.items():
            assert hashlib.file_digest(tf.extractfile(name), 'sha256').hexdigest() == expected
    temp.replace(archive)
    save(out/'archive_manifest.json', dict(files=hashes, archive_sha256=sha(archive)))
    for p in paths:
        p.unlink()
    for p in sorted((p for p in out.rglob('*') if p.is_dir()), key=lambda p:len(p.parts), reverse=True):
        if not any(p.iterdir()):
            p.rmdir()


def run(root, task_index, smoke):
    import numpy as np
    import h5py
    from gwpy.timeseries import TimeSeries
    from starccato_lvk import bayeswave as bw
    protocol = json.loads((root/'pilot.json').read_text())
    task = protocol['tasks'][task_index]
    # Verify manifest on every invocation, including checkpoint resumes.
    selected = next(e for e in protocol['events'] if e['id'] == task['event'])
    assert sha(task['manifest']) == selected['manifest_sha256']
    out = root / ('smoke' if smoke else 'runs') / task['event'] / task['cls'] / f"seed{task['seed']}"
    if (out/'pilot_status.json').is_file() and json.loads((out/'pilot_status.json').read_text()).get('state') == 'complete':
        print('Already complete:', out)
        return
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    previous_attempts = []
    status_path = out/'pilot_status.json'
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        previous_attempts = previous.get('previous_attempts', []) + [{k:v for k,v in previous.items() if k != 'previous_attempts'}]
    state = dict(task=task, smoke=smoke, job_id=os.environ.get('SLURM_JOB_ID'), started=started, convergence='not assessed', runner_sha256=sha(__file__), wrapper_sha256=sha(bw.__file__), protocol_sha256=sha(root/'pilot.json'), previous_attempts=previous_attempts, resume_attempt_limit=1000)
    save(out/'pilot_status.json', dict(state, state='running'))
    try:
        manifest = bw.load_event_manifest(Path(task['manifest']))
        for paths in manifest['bundles'].values():
            for path in paths.values():
                rel = str(Path(path).relative_to(root.parent/'snapshot'))
                assert sha(path) == manifest['bundle_sha256'][rel]
        inputs = bw.detector_inputs(manifest, Path(task['manifest']), task['cls'], out, sample_rate=4096)
        assert all(x.psd_length == 64 and x.duration == 4 for x in inputs)
        bw.prepare_frames(inputs)
        audit = []
        for item in inputs:
            with h5py.File(item.bundle) as h:
                expected = h['strain/values'][:]
            got = np.asarray(TimeSeries.read(item.frame, channel=item.channel, start=item.t0, end=item.t0+item.duration))
            np.testing.assert_array_equal(got, expected)
            audit.append(dict(ifo=item.ifo, t0=item.t0, samples=len(got), analysis_sha256=hashlib.sha256(got.tobytes()).hexdigest(), exact_frame_roundtrip=True, psd_seconds=item.psd_length))
        save(out/'frame_audit.json', audit)
        bw.bayeswave_command = scoped_command(bw.bayeswave_command)
        bw.bayeswave_post_command = scoped_command(bw.bayeswave_post_command)
        settings = dict(iterations=10000,burnin=1000,chains=8,threads=4) if smoke else protocol['production']
        env = '/fred/oz980/avajpeyi/envs/bayeswave/bin/'
        argv = [task['manifest'], '--class', task['cls'], '--output', str(out), '--sample-rate', '4096', '--seed', str(task['seed']), '--checkpoint-interval-hours', '.25', '--max-resumes', '1000', '--execute', '--bayeswave-executable', env+'BayesWave', '--post-executable', env+'BayesWavePost']
        for key,value in settings.items():
            argv += ['--'+key,str(value)]
        if smoke:
            argv += ['--skip-post']
        rc = bw.main(argv)
        assert rc == 0
        result = json.loads((out/'result.json').read_text())
        result['comparison_scope'] = protocol['comparison_scope']
        result['pilot_convergence'] = 'not assessed; smoke only' if smoke else 'awaiting three-seed and TI diagnostics'
        save(out/'result.json',result)
        if not smoke:
            archive_completed(out)
        elapsed = time.time()-started
        save(out/'pilot_status.json',dict(state,state='complete',elapsed_seconds=elapsed,all_attempts_elapsed_seconds=elapsed+sum(x.get('elapsed_seconds',0) for x in previous_attempts)))
    except Exception as exc:
        save(out/'pilot_status.json',dict(state,state='failed',elapsed_seconds=time.time()-started,error=repr(exc)))
        raise


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['freeze','run'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--task',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.mode=='freeze':
        if (a.root/'pilot.json').exists():
            raise SystemExit('Refusing to overwrite frozen pilot')
        freeze(a.root,a.snapshot)
    else:
        run(a.root,a.task,a.smoke)
