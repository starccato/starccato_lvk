"""Validation events must not influence the learned blip denoiser."""
import importlib.util
from pathlib import Path
import sys
import numpy as np

STUDIES = Path(__file__).resolve().parents[1] / 'studies'
sys.path.insert(0, str(STUDIES))
from build_blip_training_set import fit_grouped_preprocessor


def test_validation_changes_cannot_change_training_preprocessor():
    rng = np.random.default_rng(7)
    cores = [{'event_id':f'H1:{i}', 'core_wh':rng.normal(size=32)} for i in range(30)]
    train, val, mean, basis, singular = fit_grouped_preprocessor(cores, rank=3)
    changed = [dict(c) for c in cores]
    for i in val:
        changed[i]['core_wh'] = rng.normal(size=32) * 1e6
    train2, val2, mean2, basis2, singular2 = fit_grouped_preprocessor(changed, rank=3)
    for a,b in zip((train,val,mean,basis,singular),(train2,val2,mean2,basis2,singular2)):
        np.testing.assert_array_equal(a,b)
    assert not set(train) & set(val)
