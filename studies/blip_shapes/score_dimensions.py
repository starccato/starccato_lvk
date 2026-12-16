"""Recheck trained weights and score the fixed direct-white validation split."""

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import h5py
import jax.numpy as jnp
import numpy as np
from cores import digest, normalize, require, transform
from dimensions import DATA, FRESH, SPLIT, WIDTHS, config_for, inputs, location
from scipy.stats import pearsonr
from starccato_jax.vae import StarccatoVAE
from starccato_jax.vae.core.io import array_sha256
from study import event_mse

REFERENCE = "b66e0e7c5064407f0efa2e618725c1df6478f6c82725a68a5f12f41c41183287"


def validate_vae(folder, config, binding, data, receipt):
    for name in ("model.h5", "losses.h5"):
        if name in receipt:
            require(digest(folder / name) == receipt[name], f"changed {name}")
    with h5py.File(folder / "model.h5") as f:
        cfg = json.loads(f["config"][()])
        require(dict(cfg, dataset=config.dataset) == asdict(config), "config mismatch")
        meta = json.loads(f["artifact_metadata"][()])
    for key in ("train_sha256", "validation_sha256"):
        require(meta["training_data"][key] == binding[key], "changed partitions")
    with h5py.File(folder / "losses.h5") as f:
        history = f["losses/val_metrics/reconstruction_loss"][:]
    best, chosen = np.inf, 0
    for epoch, loss in enumerate(history, 1):
        require(np.isfinite(loss) and loss > 0, "invalid loss")
        if loss + config.early_stopping_min_delta < best:
            best, chosen = loss, epoch
        if epoch - chosen >= config.early_stopping_patience:
            break
    info = meta["training"]
    require(
        epoch
        == info["recorded_epochs"]
        == min(config.epochs, chosen + config.early_stopping_patience)
        and chosen == info["best_epoch"]
        and best == info["best_validation_reconstruction_loss"],
        "early stopping mismatch",
    )
    net = StarccatoVAE(str(folder.resolve()))
    require(
        net.latent_dim == config.latent_dim
        and net.data_dim == 512
        and net.normalize_decoder_output,
        "wrong shape",
    )
    z = net.encode_mean(data.val)
    pred = np.asarray(net.generate(z))
    np.testing.assert_allclose(
        np.mean((pred - np.asarray(data.val)) ** 2), best, rtol=1e-9
    )
    return np.asarray(z), pred, net, info


def measure(z, pred, val, psd):
    # Compare after the same detector mask. Keep the noisy target unchanged.
    rendered = normalize(transform(pred, np.repeat(psd, 2, axis=0), "mask"))
    losses = event_mse(rendered, val)
    cosine = np.mean(rendered * val, axis=1).reshape(-1, 2).mean(axis=1)
    np.testing.assert_allclose(losses, 2 - 2 * cosine, atol=1e-12, rtol=0)
    canonical = z[::2]
    sd = canonical.std(axis=0, ddof=1)
    require(np.all(sd > 1e-12), "constant latent")
    corr = np.corrcoef(canonical, rowvar=False)
    i, j = np.triu_indices(corr.shape[0], 1)
    r = corr[i, j]
    np.testing.assert_allclose(
        r,
        pearsonr(canonical[:, i], canonical[:, j], axis=0).statistic,
        atol=1e-12,
        rtol=0,
    )
    require(np.isfinite(r).all() and np.isfinite(losses).all(), "non-finite score")
    return losses, corr, sd


def write_table(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(root, output):
    start = time.monotonic()
    data, sample, binding = inputs(root)
    reference = root / "input/rank-sweep/sweep.json"
    require(digest(reference) == REFERENCE, "wrong reference sweep")
    ref = json.loads(reference.read_bytes())
    val, train = np.asarray(data.val), np.asarray(data.train)
    psd = sample.psd[sample.n_train :]
    require(
        array_sha256(psd) == ref["spectra_sha256"]
        and ref["dataset_sha256"] == DATA
        and ref["split_sha256"] == SPLIT,
        "wrong comparison inputs",
    )
    np.testing.assert_array_equal(
        sample.groups[sample.n_train :], ref["validation_ids"]
    )
    require(np.all(val[::2, 256] > 0), "wrong validation polarity")
    archive = {
        (r["summary"]["method"], r["summary"]["size"], r["summary"]["seed"]): r
        for r in ref["runs"]
    }
    mean = train.mean(0)
    _, s, vt = np.linalg.svd(train - mean, full_matrices=False)
    np.testing.assert_allclose(vt[:32] @ vt[:32].T, np.eye(32), atol=1e-12)
    rng = np.random.default_rng(42)
    gallery = {"Training": train[::2][rng.choice(1000, 3, replace=False)]}
    results, pairs, checks, detail = [], [], [], {}
    for d in WIDTHS:
        for seed in (None, 0, 1, 2):
            model = "PCA" if seed is None else "VAE"
            identity = {"model": model, "size": d, "seed": seed}
            old = archive.get((model, d, seed))
            stats = {
                "origin": "training SVD",
                "best_epoch": None,
                "epochs": None,
                "fit_seconds": None,
            }
            if seed is None:
                basis = vt[:d].T * (s[:d] / np.sqrt(len(train) - 1))
                z = (val - mean) @ np.linalg.pinv(basis).T
                pred = mean + z @ basis.T
                np.testing.assert_allclose(
                    pred, mean + (val - mean) @ vt[:d].T @ vt[:d], atol=1e-12
                )
                stats["artifact_sha256"] = array_sha256(basis)
                if d == 4:
                    gallery[model] = mean + rng.normal(size=(3, d)) @ basis.T
            else:
                folder = location(root, d, seed)
                cfg = config_for(root, data, d, seed)
                if d in FRESH:
                    receipt = json.loads((folder / "complete.json").read_bytes())
                    hashes = {"model.h5": receipt["sha256"]}
                    stats.update(origin="refit", fit_seconds=receipt["seconds"])
                else:
                    hashes = old["files"]
                    stats.update(origin="replay")
                z, pred, net, training = validate_vae(
                    folder, cfg, binding, data, hashes
                )
                stats.update(
                    best_epoch=training["best_epoch"],
                    epochs=training["recorded_epochs"],
                    artifact_sha256=hashes["model.h5"],
                )
                if d == 4 and seed == 0:
                    gallery[model] = np.asarray(
                        net.generate(jnp.asarray(rng.normal(size=(3, d))))
                    )
            losses, corr, sd = measure(z, pred, val, psd)
            i, j = np.triu_indices(d, 1)
            absolute = abs(corr[i, j])
            delta = None
            if old:
                delta = float(abs(losses - old["event_mse"]).max())
                if seed is None or d not in FRESH:
                    np.testing.assert_allclose(
                        losses, old["event_mse"], rtol=0, atol=1e-10
                    )
                    expected = np.asarray(old["correlation"])
                    if seed is None:
                        # SVD can flip whole axes. Use only the first row to infer
                        # those signs, then check every pair, including its sign.
                        signs = np.where(corr[0] * expected[0] < 0, -1, 1)
                        expected = expected * np.outer(signs, signs)
                    np.testing.assert_allclose(corr, expected, rtol=0, atol=1e-10)
            results.append(
                {
                    **identity,
                    "mse": losses.mean(),
                    "latent_events": len(losses),
                    "mean_abs_latent_r": absolute.mean(),
                    "max_abs_latent_r": absolute.max(),
                }
            )
            pairs.extend(
                {**identity, "i": a + 1, "j": b + 1, "pearson_r": corr[a, b]}
                for a, b in zip(i, j)
            )
            checks.append(
                {
                    **identity,
                    **stats,
                    "pair_count": len(i),
                    "min_sd": sd.min(),
                    "sd_below_0.1": int((sd < 0.1).sum()),
                    "max_event_delta_to_archive": delta,
                }
            )
            label = f"{model}{d}" + ("" if seed is None else f"_s{seed}")
            detail[label] = {"sd": sd.tolist(), "event_mse": losses.tolist()}
            print(label, losses.mean(), absolute.mean(), delta, flush=True)
    require(len(results) == 32 and len(checks) == 32, "missing fits")
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "blip.csv", results)
    write_table(output / "blip-pairs.csv", pairs)
    write_table(output / "validation.csv", checks)
    np.savez(output / "gallery.npz", **gallery)
    (output / "events.json").write_text(json.dumps(detail, allow_nan=False))
    (output / "run.json").write_text(
        json.dumps(
            {
                "dataset": DATA,
                "split": SPLIT,
                "reference": REFERENCE,
                "scoring_seconds": time.monotonic() - start,
                "fits": len(results),
                "pairs": len(pairs),
                "fresh_seconds": sum(r["fit_seconds"] or 0 for r in checks),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.root, args.output)
