"""Replot the two archived JAXNS signal injections using their original adapters."""

import sys

import matplotlib.pyplot as plt
import numpy as np
from figures import (
    COLORS,
    FITS,
    INK,
    MUTED,
    ROOT,
    check,
    latent_correlation,
    matrix_plot,
    read,
    save,
)
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import softmax

sys.path.insert(0, str(ROOT / "studies/three_case_jaxns_20261102"))
from plots import SIGMA_H, Target, load_models, resample, time_view

TRUTH = "#c24915"
DETECTORS = ("H1", "L1")
MODELS = {"VAE": "vae_d4_seed0", "PCA": "pca_gaussian_d4"}


def summaries(amplitude, h1):
    """Magnitude of source amplitude, absolute H1 peak and power centroid."""
    y = np.atleast_2d(h1)
    power = abs(np.fft.rfft(y)) ** 2
    freq = np.fft.rfftfreq(y.shape[1], 1 / 4096)
    return np.column_stack(
        (abs(amplitude), abs(y).max(axis=1), power @ freq / power.sum(axis=1))
    )


def corners(case, truth, samples):
    labels = ["Amplitude (σ)", "Peak (10⁻²³)", "Centroid (Hz)"]
    limits = []
    for j in range(3):
        vals = np.concatenate([a[:, j] for a in samples.values()])
        lo, hi = np.quantile(vals, [0.001, 0.999])
        lo, hi = min(lo, truth[j]), max(hi, truth[j])
        limits.append((lo - 0.09 * (hi - lo), hi + 0.09 * (hi - lo)))
    for name, s in samples.items():
        color = COLORS[name]
        fig = plt.figure(figsize=(4.8, 4.65))
        grid = fig.add_gridspec(
            3,
            3,
            left=0.175,
            right=0.96,
            top=0.89,
            bottom=0.135,
            wspace=0.09,
            hspace=0.09,
        )
        for i in range(3):
            for j in range(i + 1):
                ax = fig.add_subplot(grid[i, j])
                ax.set_xlim(limits[j])
                ax.tick_params(labelsize=9, pad=4)
                ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
                if i == j:
                    counts, edges = np.histogram(s[:, j], bins=36, range=limits[j])
                    smooth = gaussian_filter1d(counts.astype(float), 1)
                    centers = (edges[:-1] + edges[1:]) / 2
                    ax.fill_between(centers, smooth, color=color, alpha=0.19)
                    ax.plot(centers, smooth, color=color, lw=1.4)
                    ax.set(yticks=[], ylim=(0, 1.1 * smooth.max()))
                    ax.spines["left"].set_visible(False)
                    if i == 0:
                        ax.set_title(name + " · 4D", color=color, loc="left")
                else:
                    h, x, y = np.histogram2d(
                        s[:, j], s[:, i], bins=38, range=[limits[j], limits[i]]
                    )
                    mass = gaussian_filter(h.T, 1.25)
                    ranked = np.sort(mass.ravel())[::-1]
                    levels = ranked[
                        np.searchsorted(np.cumsum(ranked) / ranked.sum(), [0.9, 0.5])
                    ]
                    centers = ((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2)
                    for alpha, level in zip([0.14, 0.27], levels):
                        ax.contourf(
                            *centers,
                            mass,
                            levels=[level, mass.max() + 1],
                            colors=[color],
                            alpha=alpha,
                        )
                    ax.contour(
                        *centers, mass, levels=levels, colors=[color], linewidths=1.2
                    )
                    ax.set_ylim(limits[i])
                    ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
                    ax.axhline(truth[i], color=TRUTH, lw=1.25)
                    ax.scatter(
                        truth[j],
                        truth[i],
                        s=25,
                        color=TRUTH,
                        edgecolor="white",
                        lw=0.7,
                        zorder=4,
                    )
                ax.axvline(truth[j], color=TRUTH, lw=1.25)
                if i == 2:
                    ax.set_xlabel(labels[j], fontsize=10)
                else:
                    ax.tick_params(labelbottom=False)
                if j == 0 and i > 0:
                    ax.set_ylabel(labels[i], fontsize=10)
                else:
                    ax.tick_params(labelleft=False)
        save(fig, case + "-corners-" + name.lower())


def recovery(case, models, geo):
    info = read(FITS / "plan.json")
    path = FITS / f"{case}_input.npz"
    check(path, info["input_hashes"][case])
    source = np.load(path)
    data = [source[d] for d in DETECTORS]
    columns = [geo[d + "_signal"] for d in DETECTORS]
    np.testing.assert_allclose(sum(x @ x for x in data), 64)

    def strain(x, d):
        return time_view(x, geo[d + "_chol"], geo[d + "_weight"])

    truth = [strain(x, d) for d, x in zip(DETECTORS, data)]
    t = (np.arange(2048) - 1024) * 1000 / 4096
    mask = abs(t) <= 45
    results = {}
    panels = []
    for col, (label, model) in enumerate(MODELS.items()):
        fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.6), sharex=True)
        fig.subplots_adjust(0.19, 0.15, 0.96, 0.88, hspace=0.18)
        panels.append((label, fig, axes))
        color = COLORS[label]
        target = Target(
            [models[model]],
            {"fourier": columns, "gaussian": columns},
            {"fourier": data, "gaussian": data},
            name=case,
            role="signal",
        )
        draws = []
        latents, weights = [], []
        for rep in (0, 1):
            base = FITS / "fits" / case / model / f"run{rep}"
            meta = read(base.with_suffix(".json"))
            if (
                meta["target_fingerprint"] != target.fingerprint
                or meta["status"] != "complete"
            ):
                raise ValueError("Posterior does not match completed target")
            path = base.with_suffix(".npz")
            check(path, meta["posterior_sha256"])
            a = np.load(path)
            latents.append(a["latents"])
            weights.append(softmax(a["log_weights"]))
            draws.append(resample(a["latents"], a["log_weights"], 2048, 1729 + rep))
        # Give the two independent runs equal total weight before pooling.
        corr = latent_correlation(np.concatenate(latents), np.concatenate(weights))
        matrix_plot(case, label, corr)
        print(case, label, "posterior correlations", corr.round(3))
        amp, wave = target.posterior(
            np.concatenate(draws), "fourier", seed=20261102 + col
        )
        for k, d in enumerate(DETECTORS):
            y = strain((wave[0] / SIGMA_H) @ columns[k].T, d)
            if d == "H1":
                results[label] = summaries(amp[:, 0], y)
            ax = axes[k]
            low, mid, high = np.quantile(y[:, mask], [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(t[mask], low, high, color=color, alpha=0.23, lw=0)
            ax.plot(t[mask], mid, color=color, lw=1.25)
            ax.plot(t[mask], truth[k][mask], color=TRUTH, lw=1.1)
            ax.set(xlim=(-45, 45), xticks=[-40, -20, 0, 20, 40])
            ax.grid(axis="y")
            ax.set_ylabel(d + " strain (10⁻²³)")
            if k == 0:
                ax.set_title(label + " · 4D", color=color)
    # Use identical detector scales for both posterior predictions.
    for k in range(2):
        bounds = [axes[k].get_ylim() for _, _, axes in panels]
        for _, _, axes in panels:
            axes[k].set_ylim(min(b[0] for b in bounds), max(b[1] for b in bounds))
    for label, fig, _ in panels:
        fig.supxlabel("Time from frame centre (ms)", fontsize=11, color=MUTED, y=0.01)
        save(fig, case + "-prediction-" + label.lower())
    values = summaries(source["amplitude"], truth[0])[0]
    print(
        case,
        "truth",
        values,
        "medians",
        {k: np.median(v, 0) for k, v in results.items()},
    )
    corners(case, values, results)


def overview():
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 3.25), sharex=True, sharey=True)
    fig.subplots_adjust(0.085, 0.2, 0.975, 0.83, wspace=0.11, hspace=0.15)
    t = (np.arange(2048) - 1024) * 1000 / 4096
    mask = abs(t) <= 45
    geo = np.load(FITS / "geometry.npz")
    for col, (case, title) in enumerate(
        [("ccsn_w15_5", "Shared CCSN"), ("blip", "Local Blip")]
    ):
        path = FITS / f"{case}_input.npz"
        check(path, read(FITS / "plan.json")["input_hashes"][case])
        source = np.load(path)
        axes[0, col].set_title(title)
        for k, d in enumerate(DETECTORS):
            y = time_view(source[d], geo[d + "_chol"], geo[d + "_weight"])
            ax = axes[k, col]
            ax.spines[:].set_visible(False)
            ax.set(xlim=(-45, 45), xticks=[-40, -20, 0, 20, 40], yticks=[])
            ax.axhline(0, color="#d9e2e8", lw=0.9)
            ax.plot(t[mask], y[mask], color=[INK, "#007568"][k], lw=1.45)
            if col == 0:
                ax.set_ylabel(d, rotation=0, labelpad=20, va="center", weight="bold")
    fig.supxlabel("Time from frame centre (ms)", fontsize=11, color=MUTED, y=0.01)
    save(fig, "network")


if __name__ == "__main__":
    check(FITS / "geometry.npz", read(FITS / "plan.json")["geometry_sha256"])
    models = load_models(list(MODELS.values()))
    with np.load(FITS / "geometry.npz") as geo:
        for case in ["ccsn_w15_5", "ccsn_w0"]:
            recovery(case, models, geo)
    overview()
