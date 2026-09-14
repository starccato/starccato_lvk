"""Check amplitude/time quadrature resolution at archived posterior points.

This is a likelihood-integral check, not a new evidence calculation. Older
posterior samples select challenging points; no posterior correctness is assumed.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from scipy.special import logsumexp
from local_network_detection_check import WORKSPACE, _local_bundles
from starccato_lvk.analysis import main as am
from starccato_lvk.analysis import jim_likelihood as jl
from starccato_lvk.analysis.noise_evidence import band_quantities


def main():
    rows = []
    cases = [
        ("ccsne_e618", "local_ppc_v044/rn_H1_L1/e618", "inj_ccsn", "signal"),
        (
            "real_blip_e0",
            "local_ppc_tmarg_h1l1/rn_H1_L1/e0",
            "real_glitch",
            "glitch_l1",
        ),
    ]
    for case, rel, cls, component in cases:
        event = WORKSPACE / rel
        manifest = json.loads((event / "manifest.json").read_text())
        prep = am.prepare_multi_detector_data(
            ["H1", "L1"],
            bundle_paths=_local_bundles(event, cls),
            flow=300.0,
            fmax=800.0,
        )
        params = {
            **am.DEFAULT_EXTRINSICS,
            **manifest["sky"],
            "trigger_time": prep.trigger_time,
            "gmst": prep.gmst,
            "t_c": 0.0,
            "log_amp": 0.0,
        }
        if component == "signal":
            wf = am.StarccatoJimWaveform(
                model=am.resolve_model("ccsne"),
                sample_rate=4096.0,
                window=prep.window,
            )
            detectors = prep.detectors
            host = next(
                d for d in detectors if d.name == manifest["glitch_det"]
            )
            centre = -float(
                host.delay_from_geocenter(
                    params["ra"], params["dec"], params["gmst"]
                )
            )
        else:
            wf = am.StarccatoGlitchWaveform(
                model=am.resolve_model("blip"),
                sample_rate=4096.0,
                window=prep.window,
                strain_scale=1e-21,
            )
            detectors = [
                am._clone_no_response_detector(
                    next(d for d in prep.detectors if d.name == "L1")
                )
            ]
            centre = 0.0
        like = am.build_transient_likelihood(
            detectors,
            wf,
            trigger_time=prep.trigger_time,
            duration=prep.duration,
            post_trigger_duration=prep.post_trigger_duration,
        )
        samples = np.load(event / cls / "analysis" / component / "samples.npz")
        size = len(samples[wf.latent_names[0]])
        for index in [0, size // 2, size - 1]:
            point = {
                **params,
                **{
                    name: float(samples[name][index])
                    for name in wf.latent_names
                },
            }
            hsky = wf(like.frequencies, point)
            terms = []
            for det, band in zip(like.detectors, like.bands):
                h = band.response(det, hsky, point)
                x = np.asarray(
                    band.scatter(
                        jnp.conj(h) * band.fd_data / band.psd,
                        len(like.frequencies),
                    )
                )
                c = float(4 * prep.df * jnp.sum(jnp.abs(h) ** 2 / band.psd))
                q = band_quantities(det)
                terms.append((x, c, q.dd, q.n_bins))
            for factor in [1, 2, 4, 8, 16]:
                n = 2 * (len(like.frequencies) - 1) * factor
                t = np.fft.fftfreq(n, d=prep.df)
                keep = np.flatnonzero(abs(t - centre) <= 0.010)
                bs = [
                    2 * n * prep.df * np.fft.irfft(x, n=n)[keep]
                    for x, c, dd, bins in terms
                ]
                for nodes in [128, 512]:
                    jl._AMP_COARSE_NODES = nodes
                    jl._AMP_LOCAL_NODES = nodes
                    u, w = jl._amplitude_union_nodes(
                        jnp.asarray(sum(bs)),
                        sum(term[1] for term in terms),
                        5.0,
                    )
                    u, w = np.asarray(u), np.asarray(w)
                    amp = np.exp(u)
                    ll = np.zeros_like(u)
                    for bt, (_, c, dd, bins) in zip(bs, terms):
                        gauss = amp * bt - 0.5 * amp**2 * c
                        ll -= (bins + 100.0) * (
                            np.log((dd - 2 * gauss) / 2 + 99.0)
                            - np.log(dd / 2 + 99.0)
                        )
                    value = float(
                        logsumexp(
                            ll
                            - 0.5 * (u / 5.0) ** 2
                            - np.log(5 * np.sqrt(2 * np.pi))
                            + w
                        )
                        - np.log(len(keep))
                    )
                    rows.append(
                        dict(
                            case=case,
                            sample_index=index,
                            time_factor=factor,
                            nodes_per_part=nodes,
                            log_marginal_likelihood=value,
                        )
                    )
        print(case, "complete", flush=True)
    output = Path("out_marginal_resolution_check")
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
