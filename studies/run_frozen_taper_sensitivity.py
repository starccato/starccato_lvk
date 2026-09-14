"""Rerun three retained background/injection pairs with a 0.4 s taper.

This is a labelled sensitivity test on already examined cases, not a new
holdout or a change to the frozen primary pilot or production defaults.
"""
import hashlib
import json
from pathlib import Path
import sys
import run_frozen_coherence as runner
import evidence_comparison_models as models

root = Path(__file__).resolve().parents[1]
source = root / 'out_frozen_paired_coherence'
destination = root / 'out_frozen_taper_sensitivity'
destination.mkdir(exist_ok=True)
plan = json.loads((source / 'cohort.json').read_text())
plan['events'] = [e for e in plan['events'] if e['id'] in ['L1_1122', 'L1_781', 'L1_315']]
plan['classes'] = ['noise', 'inj_ccsn']
plan['sensitivity'] = {'roll_off_seconds': .4, 'psd_rescaling': 'none; same IG noise-scale prior',
                       'selection': 'two worst observed boundary-leakage cases and balanced-SNR16 weak-score case; post-hoc diagnostic',
                       'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       'source_cohort_sha256': hashlib.sha256((source / 'cohort.json').read_bytes()).hexdigest()}
path = destination / 'cohort.json'
if path.exists():
    assert json.loads(path.read_text()) == plan
else:
    path.write_text(json.dumps(plan, indent=2))
(destination / 'data').mkdir(exist_ok=True)
for event in plan['events']:
    link = destination / 'data' / event['id']
    if not link.exists():
        link.symlink_to(source / 'data' / event['id'], target_is_directory=True)
original = models.am.prepare_multi_detector_data


def longer_taper(*args, **kwargs):
    return original(*args, **{**kwargs, 'roll_off': .4})


models.am.prepare_multi_detector_data = longer_taper
sys.argv = [sys.argv[0], '--cohort-dir', str(destination)]
runner.main()
