"""Matched local evidence comparison. Each process is an isolated study adapter."""

import argparse
import json
import time
from pathlib import Path
import importlib.metadata
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import ndtr, ndtri, logsumexp, gammaln
from scipy.stats import multivariate_t
from sklearn.mixture import GaussianMixture
from numpyro.contrib.nested_sampling import NestedSampler
import numpyro.contrib.nested_sampling as ns_module
from starccato_lvk.analysis import jim_likelihood as jl
from starccato_lvk.analysis.main import _compute_log_bcr
from covariance_slice_sampler import CovarianceSliceSampler
from evidence_comparison_models import (
    CASES,
    TERMS,
    setup,
    vae_model,
    linear_model,
    LinearSurrogate,
    sha,
)


def run_ns(model, seed, nlive, slices, budget=80000):
    original = ns_module.DefaultNestedSampler

    def factory(*args, **kwargs):
        result = original(*args, **kwargs)
        old = result._nested_sampler.sampler
        result._nested_sampler.sampler = CovarianceSliceSampler(
            model=old.model,
            num_slices=old.model.U_ndims * slices,
            num_phantom_save=old.num_phantom_save,
            midpoint_shrink=False,
            perfect=True,
        )
        return result

    ns_module.DefaultNestedSampler = factory
    try:
        ns = NestedSampler(
            model,
            constructor_kwargs=dict(
                num_live_points=nlive,
                max_samples=budget,
                gradient_guided=False,
                difficult_model=True,
                verbose=False,
            ),
            termination_kwargs=dict(dlogZ=0.1, max_samples=budget),
        )
        ns.run(jax.random.PRNGKey(seed))
        diagnostic = jl._nested_diagnostics(ns._results, dlogz=0.1)
        samples = {
            k: np.asarray(v)
            for k, v in ns.get_samples(
                jax.random.PRNGKey(seed + 1), 3000
            ).items()
        }
        return diagnostic, samples
    finally:
        ns_module.DefaultNestedSampler = original


def to_y(samples, names, loc, scale, uniform):
    x = (np.column_stack([samples[n] for n in names]) - loc) / scale
    x[:, uniform] = ndtri(np.clip(x[:, uniform], 1e-12, 1 - 1e-12))
    return x


class Proposal:
    def __init__(self, pilot, seed):
        self.centre = pilot.mean(axis=0)
        self.scale = np.maximum(pilot.std(axis=0), 1e-5)
        white = (pilot - self.centre) / self.scale
        self.gmm = GaussianMixture(
            n_components=4, reg_covar=1e-5, n_init=2, random_state=seed
        ).fit(white)
        self.d = pilot.shape[1]
        self.means = self.gmm.means_ * self.scale + self.centre
        self.covs = (
            self.gmm.covariances_
            * self.scale[None, :, None]
            * self.scale[None, None, :]
            * 1.5
        )
        self.weights = np.r_[0.05, 0.95 * self.gmm.weights_]

    def draw(self, n, rng):
        assignments = rng.choice(5, size=n, p=self.weights)
        x = np.empty((n, self.d))
        for k in range(5):
            ix = np.flatnonzero(assignments == k)
            if k == 0:
                x[ix] = rng.normal(size=(len(ix), self.d))
            elif len(ix):
                x[ix] = np.asarray(
                    multivariate_t.rvs(
                        loc=self.means[k - 1],
                        shape=self.covs[k - 1],
                        df=5,
                        size=len(ix),
                        random_state=rng,
                    )
                ).reshape(-1, self.d)
        return x

    def logpdf(self, x):
        components = [
            np.log(0.05)
            - 0.5 * np.sum(x * x, axis=1)
            - 0.5 * self.d * np.log(2 * np.pi)
        ]
        for w, m, c in zip(self.weights[1:], self.means, self.covs):
            components.append(
                np.log(w) + multivariate_t.logpdf(x, loc=m, shape=c, df=5)
            )
        return logsumexp(components, axis=0)


def importance(model, names, loc, scale, uniform, pilot, seed, n):
    start = time.perf_counter()
    proposal = Proposal(to_y(pilot, names, loc, scale, uniform), seed)
    fit_seconds = time.perf_counter() - start
    logdensity = jl.build_log_density_fn(model, {})
    uniform = jnp.asarray(uniform)
    locj = jnp.asarray(loc)
    scalej = jnp.asarray(scale)

    def target(y):
        unit = jnp.where(uniform, jax.scipy.special.ndtr(y), y)
        values = locj + scalej * unit
        logjac = jnp.sum(jnp.log(scalej)) + jnp.sum(
            jnp.where(uniform, -0.5 * y * y - 0.5 * jnp.log(2 * jnp.pi), 0.0)
        )
        return logdensity({k: values[i] for i, k in enumerate(names)}) + logjac

    batch = jax.jit(jax.vmap(target))
    rng = np.random.default_rng(seed)
    batches = []
    allw = []
    maxpoint = None
    maxw = -np.inf
    start = time.perf_counter()
    for bi in range(4):
        x = proposal.draw(n, rng)
        logq = proposal.logpdf(x)
        logp = []
        for chunk in np.array_split(x, n // 128):
            logp.extend(np.asarray(batch(jnp.asarray(chunk))))
        weights = np.asarray(logp) - logq
        if np.any(np.isnan(weights)):
            raise RuntimeError("NaN importance weights")
        iz = int(np.argmax(weights))
        if weights[iz] > maxw:
            maxw = weights[iz]
            maxpoint = x[iz]
        lz = float(logsumexp(weights) - np.log(n))
        ess = float(np.exp(2 * logsumexp(weights) - logsumexp(2 * weights)))
        batches.append(
            {
                "logZ": lz,
                "ess": ess,
                "max_normalized_weight": float(
                    np.exp(max(weights) - logsumexp(weights))
                ),
            }
        )
        allw.extend(weights)
    seconds = time.perf_counter() - start
    w = np.asarray(allw)
    lz = float(logsumexp(w) - np.log(len(w)))
    ess = float(np.exp(2 * logsumexp(w) - logsumexp(2 * w)))
    error = float(np.sqrt(max(0, 1 / ess - 1 / len(w))))
    scatter = float(np.std([b["logZ"] for b in batches], ddof=1))
    return {
        "logZ": lz,
        "error": error,
        "batches": batches,
        "ess": ess,
        "draws": len(w),
        "fit_seconds": fit_seconds,
        "evaluation_seconds": seconds,
        "batch_logZ_std": scatter,
        "max_normalized_weight": float(np.exp(max(w) - logsumexp(w))),
        "weight_screen_passed": bool(
            ess > 1000
            and max(b["max_normalized_weight"] for b in batches) < 0.01
            and scatter < 0.5
        ),
        "note": "Nominal Monte Carlo uncertainty; missed regions are not certified by weights. Pilot cost is added separately.",
    }, maxpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument(
        "--cases", nargs="+", choices=list(CASES), default=list(CASES)
    )
    p.add_argument("--model", choices=["vae", "linear"], default="vae")
    p.add_argument(
        "--method", choices=["reference", "importance"], default="reference"
    )
    p.add_argument("--nlive", type=int, default=500)
    p.add_argument("--slices", type=int, default=10)
    p.add_argument("--seeds", nargs="+", type=int, default=[580000])
    p.add_argument("--draws-per-batch", type=int, default=16384)
    args = p.parse_args()
    args.outdir.mkdir(exist_ok=False, parents=True)
    models = (
        {k: LinearSurrogate(k) for k in ["ccsne", "blip"]}
        if args.model == "linear"
        else {}
    )
    config = {
        **vars(args),
        "outdir": str(args.outdir),
        "packages": {
            k: importlib.metadata.version(k)
            for k in ["jax", "jaxns", "numpyro", "scipy", "scikit-learn"]
        },
        "sources": {
            str(q): sha(q)
            for q in [
                Path(__file__),
                Path("studies/evidence_comparison_models.py"),
                Path("studies/covariance_slice_sampler.py"),
                *Path("src/starccato_lvk/analysis").glob("*.py"),
            ]
        },
        "linear_models": {k: m.metadata for k, m in models.items()},
        "scope": "six-case development pilot; no production validation",
    }
    (args.outdir / "config.json").write_text(json.dumps(config, indent=2))
    for family, surrogate in models.items():
        np.savez(
            args.outdir / f"linear_{family}.npz",
            mean=surrogate.mean,
            basis=surrogate.basis,
        )
    rows = []
    for case in args.cases:
        for seed in args.seeds:
            row = {
                "case": case,
                "model": args.model,
                "method": args.method,
                "seed": seed,
                "terms": {},
                "production_validated": False,
            }
            for ti, term in enumerate(TERMS):
                started = time.perf_counter()
                print(
                    "START",
                    case,
                    term,
                    args.model,
                    args.method,
                    seed,
                    flush=True,
                )
                try:
                    like, wf, fixed, kwargs, provenance = setup(
                        case,
                        term,
                        models.get("ccsne" if term == "signal" else "blip"),
                    )
                    built = (
                        vae_model(like, wf, fixed, kwargs)
                        if args.model == "vae"
                        else linear_model(like, wf, fixed, kwargs)
                    )
                    model, names, loc, scale, uniform = built[:5]
                    setup_seconds = time.perf_counter() - started
                    ns_start = time.perf_counter()
                    diag, samples = run_ns(
                        model, seed + ti * 100, args.nlive, args.slices
                    )
                    ns_seconds = time.perf_counter() - ns_start
                    np.savez(
                        args.outdir / f"{case}_{term}_{seed}.npz", **samples
                    )
                    if args.method == "reference":
                        result = {
                            "logZ": diag["logZ"],
                            "error": diag["logZ_err"],
                            "diagnostics": diag,
                            "seconds": ns_seconds,
                            "setup_seconds": setup_seconds,
                            "valid": diag["converged"],
                        }
                    else:
                        result, maxpoint = importance(
                            model,
                            names,
                            loc,
                            scale,
                            uniform,
                            samples,
                            seed + ti * 100 + 50,
                            args.draws_per_batch,
                        )
                        result.update(
                            pilot_seconds=ns_seconds,
                            pilot_diagnostics=diag,
                            seconds=ns_seconds
                            + result["fit_seconds"]
                            + result["evaluation_seconds"],
                            setup_seconds=setup_seconds,
                            valid=False,
                        )
                    result["provenance"] = provenance
                    if args.model == "vae":
                        direct, _, _ = jl._build_numpyro_model(
                            like,
                            wf.latent_names,
                            1.0,
                            5.0,
                            fixed,
                            continuous_oversample=0,
                            **kwargs,
                        )
                        audit = {
                            k: jnp.asarray(samples[k][:16]) for k in names
                        }
                        if args.method == "importance":
                            physical = loc + scale * np.where(
                                uniform, ndtr(maxpoint), maxpoint
                            )
                            audit = {
                                k: jnp.r_[audit[k], physical[i]]
                                for i, k in enumerate(names)
                            }
                            result["largest_weight_sample"] = dict(
                                zip(names, physical.tolist())
                            )
                        delta = np.asarray(
                            jax.jit(
                                jax.vmap(jl.build_log_density_fn(model, {}))
                            )(audit)
                            - jax.jit(
                                jax.vmap(jl.build_log_density_fn(direct, {}))
                            )(audit)
                        )
                        result["projection_max_error"] = float(
                            np.max(np.abs(delta))
                        )
                        result["valid"] = bool(
                            result["valid"] and np.max(np.abs(delta)) < 0.01
                        )
                    else:
                        audit = {
                            k: jnp.asarray(samples[k][:16]) for k in names
                        }
                        delta = np.asarray(
                            jax.jit(jax.vmap(model.projection_error))(audit)
                        )
                        result["projection_max_error"] = float(
                            np.max(np.abs(delta))
                        )
                        result["valid"] = bool(
                            result["valid"] and np.max(np.abs(delta)) < 0.01
                        )
                    result["wall_seconds_including_audit"] = (
                        time.perf_counter() - started
                    )
                    row["terms"][term] = result
                    print(
                        "DONE",
                        case,
                        term,
                        {
                            k: v
                            for k, v in result.items()
                            if k
                            not in [
                                "provenance",
                                "diagnostics",
                                "pilot_diagnostics",
                                "batches",
                            ]
                        },
                        flush=True,
                    )
                except Exception as exc:
                    row["terms"][term] = {
                        "failed": True,
                        "error_message": repr(exc),
                        "seconds": time.perf_counter() - started,
                    }
                    print("FAILED", case, term, repr(exc), flush=True)
                (args.outdir / f"{case}_{seed}.json").write_text(
                    json.dumps(row, indent=2)
                )
            if all("logZ" in t for t in row["terms"].values()):
                terms = row["terms"]
                row["lnBCR"] = float(
                    _compute_log_bcr(
                        terms["signal"]["logZ"],
                        {
                            d: terms["glitch_" + d.lower()]["logZ"]
                            for d in ["H1", "L1"]
                        },
                        {"H1": 0.0, "L1": 0.0},
                        1.0,
                        0.5,
                    )
                )
            rows.append(row)
            (args.outdir / "results.json").write_text(
                json.dumps(rows, indent=2)
            )
            jax.clear_caches()


if __name__ == "__main__":
    main()
