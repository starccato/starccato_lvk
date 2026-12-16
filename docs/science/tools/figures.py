"""Render the science pages from existing local study archives. No refitting."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parents[1]
OUT = DOCS / "figures"
GRID = ROOT / "out_development_dimensions_20261023_r1"
SIGNAL = ROOT / "out_faithful_pca_vae"
BLIP = ROOT / "out_blip_direct_20261216_r1" / "results"
FITS = ROOT / "out_three_case_jaxns_20261102_r1"
INK, MUTED = "#173449", "#486073"
COLORS = {"VAE": "#7043ad", "PCA": "#007568"}
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd7de",
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelpad": 8,
        "svg.hashsalt": "starccato",
        "svg.fonttype": "none",
        "axes.axisbelow": True,
        "grid.color": "#e5ebef",
    }
)


def save(fig, name):
    path = OUT / f"{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "".join(line.rstrip() + "\n" for line in path.read_text().splitlines())
    )
    plt.close(fig)


def read(path):
    return json.loads(path.read_text())


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed archive input: {path}")


def waveforms(name, time, samples):
    fig, axes = plt.subplots(3, 3, figsize=(9.4, 3.45), sharex=True, sharey=True)
    fig.subplots_adjust(0.027, 0.18, 0.973, 0.855, wspace=0.12, hspace=0.1)
    for col, (label, waves) in enumerate(samples.items()):
        color = COLORS.get(label, INK)
        axes[0, col].set_title(label + (" prior" if col else ""), color=color)
        for ax, row in zip(axes[:, col], waves):
            ax.spines[:].set_visible(False)
            ax.set_yticks([])
            ax.axhline(0, color="#d9e2e8", lw=0.9)
            ax.plot(time, row / np.abs(row).max(), lw=1.35, color=color)
            if name == "blip":
                ax.set(xlim=(-21, 21), ylim=(-1.1, 1.1), xticks=[-15, 0, 15])
            else:
                ax.set(
                    xlim=(-15, 45), ylim=(-1.1, 1.1), xticks=[-10, 0, 10, 20, 30, 40]
                )
    fig.supxlabel("Time (ms)", y=0.015, color=MUTED, fontsize=11)
    save(fig, name + "-draws")


def latent_correlation(z, weights=None):
    """Pearson correlation across events or weighted posterior samples."""
    cov = np.cov(z, rowvar=False, aweights=weights, ddof=0)
    std = np.sqrt(np.diag(cov))
    if not np.isfinite(cov).all() or (std == 0).any():
        raise ValueError("Undefined latent correlation")
    return cov / np.outer(std, std)


def matrix_plot(name, model, corr):
    fig, ax = plt.subplots(figsize=(4.5, 3.35))
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.045, top=0.8)
    ax.set_title(model + " · 4D", color=COLORS[model], pad=24)
    ax.set_aspect("equal")
    ax.set(xlim=(0, 4), ylim=(4, 0))
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(np.arange(4) + 0.5, ["z₁", "z₂", "z₃", "z₄"])
    for i, j in np.ndindex(4, 4):
        r = corr[i, j]
        fill = "#f0f3f6" if i == j else plt.cm.RdBu(0.5 + 0.5 * r)
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=fill, ec="white", lw=2))
        label = "—" if i == j else f"{r:.2f}".replace("-0.00", "0.00").replace("-", "−")
        ax.text(
            j + 0.5,
            i + 0.5,
            label,
            ha="center",
            va="center",
            color="white" if i != j and abs(r) > 0.62 else INK,
            fontsize=12,
        )
    save(fig, f"{name}-correlation-{model.lower()}")


def metrics(name, records):
    dims = sorted({r["size"] for r in records})
    positions = np.log2(dims) if name == "blip" else np.arange(len(dims))
    reduction = np.mean if name == "blip" else np.median
    for field, title in [
        ("mse", "Mean squared error"),
        ("mean_abs_latent_r", "Latent correlation · mean |r|"),
    ]:
        fig, ax = plt.subplots(figsize=(4.7, 3.35))
        fig.subplots_adjust(0.18, 0.21, 0.96, 0.82)
        ax.set_title(title, loc="center")
        for model, color in COLORS.items():
            vals = [
                [r[field] for r in records if r["model"] == model and r["size"] == d]
                for d in dims
            ]
            mid = reduction(vals, axis=1)
            ax.errorbar(
                positions,
                mid,
                yerr=[mid - np.min(vals, 1), np.max(vals, 1) - mid],
                fmt="s--" if model == "VAE" else "o-",
                lw=2.1,
                ms=6,
                capsize=4,
                color=color,
                label=model,
                elinewidth=1.3,
            )
        ax.set(
            xticks=positions,
            xticklabels=dims,
            xlabel="Latent size",
            xlim=(positions[0] - 0.17, positions[-1] + 0.17),
        )
        ax.grid(axis="y")
        if field == "mse" and name == "ccsn":
            ax.set_yscale("log")
            ticks = [0.03, 0.05, 0.1, 0.2, 0.3]
            ax.set_yticks(ticks, [str(x) for x in ticks])
            ax.minorticks_off()
        elif field == "mse":
            ax.set_ylim(top=max(0.19, ax.get_ylim()[1]))
        else:
            ax.set_ylim(0, 0.8)
        ax.legend(
            frameon=False,
            loc="lower left" if field == "mse" and name == "ccsn" else "upper right",
            ncol=2,
            columnspacing=1.2,
            fontsize=10,
        )
        save(fig, name + ("-mse" if field == "mse" else "-latent"))


def render_blip():
    # The scoring program validates all fits before writing these products.
    with (BLIP / "blip.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r["size"] = int(r["size"])
        for field in ("mse", "mean_abs_latent_r"):
            r[field] = float(r[field])
    if len(rows) != 32 or any(int(r["latent_events"]) != 150 for r in rows):
        raise ValueError("Incomplete direct-white sweep")
    with (BLIP / "blip-pairs.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    for model in COLORS:
        matrix = np.eye(4)
        selected = [
            r
            for r in pairs
            if r["size"] == "4" and r["model"] == model and r["seed"] in ("", "0")
        ]
        if len(selected) != 6:
            raise ValueError("Missing matrix pairs")
        for r in selected:
            i, j = int(r["i"]) - 1, int(r["j"]) - 1
            matrix[i, j] = matrix[j, i] = float(r["pearson_r"])
        matrix_plot("blip", model, matrix)
    with np.load(BLIP / "gallery.npz") as gallery:
        waveforms(
            "blip",
            (np.arange(512) - 256) * 1000 / 4096,
            {k: gallery[k] for k in ("Training", "VAE", "PCA")},
        )
    metrics("blip", rows)
    for file in ("blip.csv", "blip-pairs.csv"):
        (OUT / file).write_bytes((BLIP / file).read_bytes())


def render_ccsn():
    import jax.numpy as jnp
    from flax.serialization import msgpack_restore
    from starccato_jax.vae.core.model import VAE

    name = "ccsn"
    train = np.load(SIGNAL / "waveforms_train.npz")
    x, time = train["x"], train["time"] * 1000
    val = np.load(SIGNAL / "waveforms_evidence_validation.npz")["x"]
    rng = np.random.default_rng(42)
    samples = {"Training": x[rng.choice(len(x), 3, replace=False)]}
    records = []
    pairs = []
    with open(GRID / "reconstruction_grid.csv") as stream:
        grid = list(csv.DictReader(stream))
    for row in grid:
        if row["population"] != "CCSN":
            continue
        d, seed, model = int(row["dimension"]), int(row["seed"]), row["family"]
        display = d == 4 and seed == 0
        if model == "PCA":
            pca = np.load(SIGNAL / f"models/pca_gaussian_d{d}.npz")
            mu, basis = pca["mean"], pca["basis"]
            z = np.linalg.lstsq(basis, (val - mu).T, rcond=None)[0].T
            pred = mu + z @ basis.T
            if display:
                samples[model] = mu + rng.normal(size=(3, d)) @ basis.T
        else:
            base = SIGNAL if d < 32 else GRID / "ccsne"
            steps = 8000 if d <= 8 else 16000
            fit = read(base / f"models/vae_d{d}_seed{seed}/fit_{steps}.json")
            artifact = base / fit["best_params"]
            check(artifact, fit["artifact_sha256"])
            params = {"params": msgpack_restore(artifact.read_bytes())}
            net = VAE(latents=d, data_dim=val.shape[1], normalize_decoder_output=True)
            pred, z, _ = net.apply(
                params, jnp.asarray(val), method=net.reconstruct_from_mean
            )
            if display:
                samples[model] = np.asarray(
                    net.apply(
                        params,
                        jnp.asarray(rng.normal(size=(3, d))),
                        method=net.generate,
                    )
                )
        a, b = val.astype(float), np.asarray(pred, dtype=float)
        mse = np.median(np.mean((a - b) ** 2, axis=1))
        np.testing.assert_allclose(mse, float(row["median_mse"]), rtol=2e-5, atol=1e-8)
        codes = np.asarray(z, dtype=float)
        if codes.shape != (194, d):
            raise ValueError("Unexpected validation code shape")
        corr = latent_correlation(codes)
        i, j = np.triu_indices(d, k=1)
        absolute = abs(corr[i, j])
        fit_id = {"model": model, "size": d, "seed": seed if model == "VAE" else ""}
        records.append(
            {
                **fit_id,
                "mse": mse,
                "latent_events": len(codes),
                "mean_abs_latent_r": absolute.mean(),
                "max_abs_latent_r": absolute.max(),
            }
        )
        pairs.extend(
            {**fit_id, "i": a + 1, "j": b + 1, "pearson_r": corr[a, b]}
            for a, b in zip(i, j)
        )
        if display:
            matrix_plot(name, model, corr)
    if len(records) != 16:
        raise ValueError("Incomplete model grid")
    for suffix, rows in [("", records), ("-pairs", pairs)]:
        with (OUT / f"{name}{suffix}.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    waveforms(name, time, {k: samples[k] for k in ("Training", "VAE", "PCA")})
    metrics(name, records)


if __name__ == "__main__":
    render_ccsn()
    render_blip()
