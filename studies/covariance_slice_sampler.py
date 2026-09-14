"""Experimental covariance-scaled JAXNS slice proposals.

Uses the installed JAXNS constraint/bracket implementation; fixes the live-cloud
covariance during each replacement chain. Private backend API, local studies
only. No model, prior, likelihood, or evidence-weight changes.
"""

import jax
import jax.numpy as jnp
from jaxns.samplers import uni_slice_sampler as us
from jaxns.samplers.bases import SeedPoint
from jaxns.nested_samplers.common.types import Sample


class CovarianceSliceSampler(us.UniDimSliceSampler):
    def _pre_process(self, ephemeral_state):
        cloud = ephemeral_state.live_points_collection
        x = cloud.U_sample
        centered = x - jnp.mean(x, axis=0)
        cov = centered.T @ centered / x.shape[0]
        ridge = 1e-10 * jnp.trace(cov) / x.shape[1] + 1e-16
        factor = jnp.linalg.cholesky(cov + ridge * jnp.eye(x.shape[1]))
        return cloud, factor

    def _post_process(self, ephemeral_state, sampler_state):
        return self._pre_process(ephemeral_state)

    def get_seed_point(self, key, sampler_state, log_L_constraint):
        return super().get_seed_point(key, sampler_state[0], log_L_constraint)

    def get_sample_from_seed(
        self, key, seed_point, log_L_constraint, sampler_state
    ):
        factor = sampler_state[1]
        initial = Sample(
            U_sample=seed_point.U0,
            log_L=seed_point.log_L0,
            log_L_constraint=log_L_constraint,
            num_likelihood_evaluations=jnp.asarray(
                0, us.mp_policy.count_dtype
            ),
        )

        def step(current, inputs):
            key, alpha = inputs
            normal_key, axis_key, choose_key, proposal_key = jax.random.split(
                key, 4
            )
            vector = factor @ jax.random.normal(
                normal_key,
                shape=seed_point.U0.shape,
                dtype=us.mp_policy.measure_dtype,
            )
            vector = vector / jnp.linalg.norm(vector)
            axis = jax.nn.one_hot(
                jax.random.randint(axis_key, (), 0, vector.size),
                vector.size,
                dtype=vector.dtype,
            )
            direction = jnp.where(
                jax.random.uniform(choose_key) < 0.1, axis, vector
            )
            u, _, logl, calls = us._new_proposal(
                key=proposal_key,
                seed_point=SeedPoint(
                    U0=current.U_sample, log_L0=current.log_L
                ),
                direction=direction,
                midpoint_shrink=False,
                alpha=alpha,
                perfect=True,
                gradient_slice=False,
                gradient_guided=False,
                log_L_constraint=log_L_constraint,
                log_likelihood_fn=self.model.forward,
                grad_fn=jax.grad(self.model.forward),
            )
            new = Sample(
                U_sample=u,
                log_L=logl,
                log_L_constraint=log_L_constraint,
                num_likelihood_evaluations=current.num_likelihood_evaluations
                + calls,
            )
            return new, new

        final, chain = jax.lax.scan(
            step,
            initial,
            (
                jax.random.split(key, self.num_slices),
                jnp.linspace(0.5, 1.0, self.num_slices),
            ),
        )
        phantom = jax.tree.map(
            lambda v: v[-(self.num_phantom_save + 1) : -1], chain
        )
        return final, phantom


def factory(original):
    def make(*args, **kwargs):
        result = original(*args, **kwargs)
        previous = result._nested_sampler.sampler
        result._nested_sampler.sampler = CovarianceSliceSampler(
            model=previous.model,
            num_slices=previous.num_slices,
            num_phantom_save=previous.num_phantom_save,
            midpoint_shrink=False,
            perfect=True,
        )
        return result

    return make
