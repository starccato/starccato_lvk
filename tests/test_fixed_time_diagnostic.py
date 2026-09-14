import sys
from pathlib import Path
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer.util import log_density
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'studies'))
from fixed_time_utils import fix_time


def test_conditioned_evidence_does_not_include_time_prior_density():
    def base():
        t = numpyro.sample('t_c', dist.Uniform(-.01, .01))
        z = numpyro.sample('z', dist.Normal(0, 1))
        numpyro.factor('likelihood', t + z)
    joint, _ = log_density(base, (), {}, {'t_c': .002, 'z': .4})
    conditional, trace = log_density(fix_time(base, .002), (), {}, {'z': .4})
    assert 't_c' not in trace
    assert float(conditional) == pytest.approx(float(dist.Normal(0, 1).log_prob(.4)) + .402, abs=1e-6)
    assert float(joint - conditional) == pytest.approx(np.log(50), abs=1e-6)
