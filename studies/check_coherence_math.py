"""Independent dense Gaussian/sign-mixture and denominator normalization tests."""
import json
import numpy as np
import jax.numpy as jnp
from scipy.linalg import cho_factor,cho_solve
from scipy.special import logsumexp
from evidence_comparison_models import gaussian_coefficient_integral
from coherence_morphology_check import scores
rng=np.random.default_rng(749901); errors=[]
for _ in range(30):
    h=rng.normal(size=(20,6))*10**rng.uniform(-2,1)
    d=rng.normal(size=20); b=h.T@d; c=h.T@h
    value=np.logaddexp(float(gaussian_coefficient_integral(jnp.asarray(b),jnp.asarray(c))),float(gaussian_coefficient_integral(jnp.asarray(-b),jnp.asarray(c))))-np.log(2)
    cov=np.eye(20)+h[:,1:]@h[:,1:].T; cf=cho_factor(cov)
    vals=[]
    for sign in [-1,1]:
        r=d-sign*h[:,0]
        vals.append(-.5*r@cho_solve(cf,r)-np.log(np.diag(cf[0])).sum()+.5*d@d)
    errors.append(abs(value-(logsumexp(vals)-np.log(2))))
assert max(errors)<1e-8
for b in [-100,0,100]:
    terms={k:{'logZ':float(b)} for k in ['signal','glitch_h1','glitch_l1','independent_ccsn_h1','independent_ccsn_l1']}
    s=scores(terms)
    assert abs(s['original_lnBCR']-s['extended_lnBCR'])<1e-12
    if b==0: assert abs(s['extended_lnBCR'])<1e-12
print(json.dumps({'signed_gaussian_dense_max_error':max(errors),'normalized_mixture_limiting_cases_passed':True},indent=2))
