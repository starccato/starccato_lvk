"""Independence safeguards for donor reuse in ROC uncertainty estimates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studies'))
from roc_campaign import donor


def test_donor_covers_psd_and_avoids_all_previous_windows():
    segments = [[0,1000]]
    used = [100,170,240]
    chosen = donor(150,segments,used)
    assert chosen == 310
    assert chosen-67 >= 0 and chosen+3 <= 1000
    assert all(abs(chosen-c) >= 70 for c in used)


def test_donor_prefers_unshifted_then_past_on_tie():
    assert donor(500,[[0,1000]],[]) == 500
    assert donor(500,[[0,1000]],[500]) == 430
