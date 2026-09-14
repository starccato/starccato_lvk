import sys
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'studies'))
from weighted_vae_ranking import combine_polarities
from starccato_lvk.analysis.jim_likelihood import build_log_density_fn


def test_polarity_mixture_keeps_one_copy_of_prior():
    def positive():
        x=numpyro.sample('x',dist.Normal(0.,1.))
        numpyro.factor('likelihood',2*x)
    def negative():
        x=numpyro.sample('x',dist.Normal(0.,1.))
        numpyro.factor('likelihood',-2*x)
    mixed=combine_polarities(positive,negative,['x'],np.array([0.]),np.array([1.]),np.array([False]))
    fn=build_log_density_fn(mixed,{})
    for x in [-2.,0.,1.]:
        expected=dist.Normal(0.,1.).log_prob(x)+jnp.logaddexp(2*x,-2*x)-jnp.log(2.)
        np.testing.assert_allclose(fn({'x':jnp.asarray(x)}),expected,atol=1e-10)
