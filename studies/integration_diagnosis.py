"""Local likelihood profile and fixed-shape integration isolation.

No training changes. Archived samples select shapes, not reference posteriors.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from local_network_detection_check import WORKSPACE, _local_bundles
from starccato_lvk.analysis import main as am
from starccato_lvk.analysis import jim_likelihood as jl


def setup(component):
    event = WORKSPACE / "local_ppc_tmarg_h1l1/rn_H1_L1/e0"
    manifest = json.loads((event / "manifest.json").read_text())
    prep = am.prepare_multi_detector_data(
        ["H1", "L1"],
        bundle_paths=_local_bundles(event, "real_glitch"),
        flow=300.0,
        fmax=800.0,
    )
    fixed = {
        **am.DEFAULT_EXTRINSICS,
        **manifest["sky"],
        "trigger_time": prep.trigger_time,
        "gmst": prep.gmst,
        "t_c": 0.0,
        "log_amp": 0.0,
    }
    signal = component == "signal"
    wf = (am.StarccatoJimWaveform if signal else am.StarccatoGlitchWaveform)(
        model=am.resolve_model("ccsne" if signal else "blip_o3_pca8"),
        sample_rate=4096.0,
        window=prep.window,
        strain_scale=1e-21,
    )
    glitch_detector = "H1" if component == "glitch_h1" else "L1"
    dets = (
        prep.detectors
        if signal
        else [
            am._clone_no_response_detector(
                next(d for d in prep.detectors if d.name == glitch_detector)
            )
        ]
    )
    centre = (
        -float(
            next(
                d for d in dets if d.name == manifest["glitch_det"]
            ).delay_from_geocenter(fixed["ra"], fixed["dec"], fixed["gmst"])
        )
        if signal
        else 0.0
    )
    like = am.build_transient_likelihood(
        dets,
        wf,
        trigger_time=prep.trigger_time,
        duration=prep.duration,
        post_trigger_duration=prep.post_trigger_duration,
    )
    archive = event / "real_glitch/analysis" / component / "samples.npz"
    samples = np.load(archive)
    z = {k: float(samples[k][0]) for k in wf.latent_names}
    kwargs = dict(
        noise_scale_marginal=True,
        marginalize_amplitude=True,
        sample_time=True,
        sample_polarization=signal,
        tc_half_width=0.01,
        tc_centre=centre,
    )
    return like, wf, fixed, z, centre, kwargs, archive


def model_fn(like, names, fixed, kwargs, factor):
    model, _, _ = jl._build_numpyro_model(
        like, names, 1.0, 5.0, fixed, continuous_oversample=factor, **kwargs
    )
    return model, jl.build_log_density_fn(model, {})


def benchmark(fn, point, steps=1024):
    # Run distinct nearby inputs inside compiled loops. Block on device work.
    def loop(x):
        def step(total, i):
            # Vary every sampled coordinate, including time and psi. Varying
            # latents alone would let XLA hoist the time interpolation and
            # antenna rotation out of the loop, unlike a real NS trajectory.
            delta = 1e-5 * jnp.sin(i.astype(jnp.float64) + jnp.arange(x.size))
            value = fn(x + delta)
            return total + jnp.sum(value), None

        return jax.lax.scan(step, 0.0, jnp.arange(steps))[0]

    start = time.perf_counter()
    compiled = jax.jit(loop).lower(jnp.asarray(point)).compile()
    compile_s = time.perf_counter() - start
    compiled(jnp.asarray(point)).block_until_ready()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        compiled(jnp.asarray(point)).block_until_ready()
        times.append((time.perf_counter() - start) / steps)
    return dict(
        compile_seconds=compile_s,
        median_us_per_call=1e6 * float(np.median(times)),
        min_us_per_call=1e6 * min(times),
        steps=steps,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--component", choices=["signal", "glitch_l1"], default="signal"
    )
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--fixed-shape", action="store_true")
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=False)
    like, wf, fixed, z, centre, kwargs, archive = setup(args.component)
    result = dict(
        component=args.component,
        archived_shape=z,
        archive=str(archive),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        source_hashes={
            str(q): hashlib.sha256(q.read_bytes()).hexdigest()
            for q in Path("src/starccato_lvk/analysis").glob("*.py")
        },
        backend=jax.default_backend(),
        devices=[str(d) for d in jax.devices()],
    )

    def save():
        (args.outdir / "results.json").write_text(json.dumps(result, indent=2))

    sites = {**z, "t_c": centre}
    if args.component == "signal":
        sites["psi"] = float(fixed["psi"])
    names = list(sites)
    x = np.array([sites[k] for k in names])
    unpack = lambda v: {k: v[i] for i, k in enumerate(names)}
    if args.profile:
        profiles = {}
        for factor in [0, 32]:
            _, fn = model_fn(like, wf.latent_names, fixed, kwargs, factor)
            profiles[f"log_density_R{factor}"] = benchmark(
                lambda v: fn(unpack(v)), x
            )
            profiles[f"value_gradient_R{factor}"] = benchmark(
                lambda v: jax.flatten_util.ravel_pytree(
                    jax.value_and_grad(lambda w: fn(unpack(w)))(v)
                )[0],
                x,
                256,
            )
        params = lambda v: {**fixed, **unpack(v)}
        profiles["decoder_core"] = benchmark(
            lambda v: wf.core_waveform(params(v)), x
        )
        direct = lambda v: jnp.array(
            jl._direct_amplitude_coefficients(like, params(v))
        )
        coeff = jl._coefficient_fn(
            like,
            fixed,
            np.array([0]),
            2 * (len(like.frequencies) - 1),
            float(like.frequencies[1] - like.frequencies[0]),
            False,
            args.component == "signal",
            32,
        )
        profiles["direct_coefficients"] = benchmark(direct, x)
        profiles["compact_coefficients"] = benchmark(
            lambda v: jnp.array(coeff(params(v))), x
        )
        result["profile"] = profiles
        save()
        print("PROFILE", profiles, flush=True)
    if args.fixed_shape:
        fixed_shape = {**fixed, **z}
        _, fn = model_fn(like, [], fixed_shape, kwargs, 32)
        prior_log = -np.log(0.02) - (
            np.log(np.pi) if args.component == "signal" else 0.0
        )

        def evaluate(v):
            s = {"t_c": v[0]}
            if args.component == "signal":
                s["psi"] = v[1]
            return fn(s) - prior_log

        batch = jax.jit(jax.vmap(evaluate))
        grids = []
        # Midpoint rules on the entire fixed finite prior; refine both axes.
        for nt, np_ in (
            [(2048, 128), (4096, 256), (8192, 512)]
            if args.component == "signal"
            else [(4096, 1), (8192, 1), (16384, 1)]
        ):
            ts = centre - 0.01 + (np.arange(nt) + 0.5) * 0.02 / nt
            ps = (np.arange(np_) + 0.5) * np.pi / np_
            accum = -np.inf
            best = (-np.inf, None)
            start = time.perf_counter()
            for t in np.array_split(ts, max(1, nt // 32)):
                tt, pp = np.meshgrid(t, ps, indexing="ij")
                points = np.stack([tt.ravel(), pp.ravel()], axis=1)
                values = np.asarray(batch(jnp.asarray(points)))
                accum = np.logaddexp(accum, logsumexp(values))
                idx = np.argmax(values)
                if values[idx] > best[0]:
                    best = (float(values[idx]), points[idx].tolist())
            grids.append(
                dict(
                    nt=nt,
                    npsi=np_,
                    logZ=float(accum - np.log(nt * np_)),
                    peak_loglike=best[0],
                    peak=best[1],
                    seconds=time.perf_counter() - start,
                )
            )
            result["fixed_shape_grid"] = grids
            save()
            print("GRID", grids[-1], flush=True)
        # Audit amplitude quadrature and direct-vs-compact at the resolved peak.
        peak = grids[-1]["peak"]
        point = {"t_c": peak[0]}
        if args.component == "signal":
            point["psi"] = peak[1]
        checks = []
        for n in [128, 256, 512, 1024]:
            jl._AMP_COARSE_NODES = jl._AMP_LOCAL_NODES = n
            for factor in [0, 32]:
                _, f = model_fn(like, [], fixed_shape, kwargs, factor)
                checks.append(
                    dict(
                        amplitude_nodes=2 * n,
                        factor=factor,
                        log_density=float(f(point)),
                    )
                )
        jl._AMP_COARSE_NODES = jl._AMP_LOCAL_NODES = 128
        result["peak_numerics"] = checks
        save()
        print("NUMERICS", checks, flush=True)
        runs = []
        for seed in [400000, 400001]:
            try:
                r = jl.run_nested_sampling(
                    like,
                    latent_names=[],
                    fixed_params=fixed_shape,
                    rng_key=jax.random.PRNGKey(seed),
                    log_amp_sigma=5.0,
                    num_live_points=250,
                    max_samples=20000,
                    num_posterior_samples=256,
                    gradient_guided=False,
                    difficult_model=True,
                    continuous_oversample=32,
                    verbose=False,
                    **kwargs,
                )
                runs.append(
                    dict(
                        seed=seed,
                        logZ=r.logZ,
                        error=r.logZ_err,
                        seconds=r.runtime,
                        diagnostics=r.extra["nested_diagnostics"],
                    )
                )
                np.savez(
                    args.outdir / f"fixed_shape_samples_{seed}.npz",
                    **r.samples,
                )
            except jl.NestedConvergenceError as e:
                runs.append(
                    dict(seed=seed, failed=True, diagnostics=e.diagnostics)
                )
            result["fixed_shape_ns"] = runs
            save()
            print("NS", runs[-1], flush=True)
    save()


if __name__ == "__main__":
    import jax.flatten_util

    main()
