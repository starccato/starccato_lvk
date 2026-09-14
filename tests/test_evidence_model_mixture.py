"""Splitting one hypothesis into identical components must not change its odds."""
import json
import math
import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'studies'))
import summarize_auto_rounds as summary


@pytest.mark.parametrize('logs', [[0, 0, 0, 0, 0], [5, -2, 3, 1, -1]])
def test_duplicate_components_preserve_normalized_evidence(tmp_path, monkeypatch, logs):
    monkeypatch.setattr(summary, 'OUT', tmp_path)
    names = ['signal', 'glitch_h1', 'glitch_l1', 'independent_ccsn_h1', 'independent_ccsn_l1']
    row = {'manifest_sha256': 'same-data', 'case': 'example', 'event': {'id': 'example'},
           'category': 'noise', 'all_term_checks_passed': True,
           'terms': {name: [{'logZ': value, 'error': .1}] * 2 for name, value in zip(names, logs)}}
    for directory in ['full_taper04', 'early_taper04']:
        (tmp_path / directory).mkdir()
        (tmp_path / directory / 'example.json').write_text(json.dumps(row))
    frame = pd.DataFrame([{'run': name, 'case': 'example'} for name in ['full_taper04', 'early_taper04']])
    result = summary.mixture_results(frame).iloc[0]
    s, b1, b2, c1, c2 = map(math.exp, logs)
    expected = math.log(s / ((.5 + .25 * b1 + .25 * c1) * (.5 + .25 * b2 + .25 * c2)))
    assert result.lnBCR == pytest.approx(expected, abs=1e-12)
    assert result.posterior_full_branch_given_signal == pytest.approx(.5)
