"""Fit or replay experimental PCA and VAE Blip shape models offline."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from cores import (
    ARMS,
    digest,
    load_sample,
    normalize,
    require,
    signed,
    training_rows,
    transform,
)
from starccato_jax.data import TrainValData
from starccato_jax.vae import StarccatoVAE
from starccato_jax.vae.config import Config
from starccato_jax.vae.core.io import array_sha256

FILES = ("dataset.npz", "pca5.npz", "pca8.npz", "blip_vae5/model.h5")


def fit(sample, directory, arm, epochs, seed):
    require(sample.n_train >= 32, "need one full batch of 64 signed rows")
    require(1 <= epochs <= 1000, "epochs must be between 1 and 1000")
    directory.mkdir(parents=True, exist_ok=False)
    train, val, scale = training_rows(sample, arm)
    provenance = dict(
        arm=arm,
        candidate_only=True,
        train_fitted_scale=scale,
        psd_sha256=array_sha256(sample.psd),
    )
    source = directory / "dataset.npz"
    np.savez(
        source,
        train=train,
        val=val,
        whitened_cores=sample.cores,
        train_groups=np.repeat(sample.groups[: sample.n_train], 2),
        val_groups=np.repeat(sample.groups[sample.n_train :], 2),
        split_metadata=json.dumps(provenance),
    )
    binding = dict(
        train_sha256=array_sha256(train),
        validation_sha256=array_sha256(val),
        dataset_sha256=digest(source),
        split_provenance=provenance,
    )
    (directory / "binding.json").write_text(json.dumps(binding, indent=2))
    mean = train.mean(axis=0)
    _, singular, vectors = np.linalg.svd(train - mean, full_matrices=False)
    for width in (5, 8):
        basis = vectors[:width].T * (
            singular[:width] / np.sqrt(len(train) - 1)
        )
        np.savez(
            directory / f"pca{width}.npz",
            mean=mean,
            basis=basis,
            training_data=json.dumps(binding),
        )

    data = TrainValData(train=jnp.asarray(train), val=jnp.asarray(val))
    with patch.object(TrainValData, "load", return_value=data):
        config = Config(
            dataset=source.name,
            train_fraction=len(train) / (len(train) + len(val)),
            seed=seed,
            data_seed=0,
            latent_dim=5,
            epochs=epochs,
            batch_size=64,
            normalize_decoder_output=True,
        )
    require(config.data is data, "trainer replaced fixed partitions")
    StarccatoVAE.train(str(directory / "blip_vae5"), config=config)
    hashes = {
        name: digest(directory / name) for name in (*FILES, "binding.json")
    }
    (directory / "fit.json").write_text(
        json.dumps({"hashes": hashes}, indent=2)
    )


def load_fit(directory, sample, inputs_hash):
    """Check both the study layout and the earlier packed model layout."""
    manifest = directory / "fit.json"
    if not manifest.exists():
        manifest = directory / "shape.json"
    hashes = json.loads(manifest.read_bytes())["hashes"]
    for name in FILES:
        require(digest(directory / name) == hashes[name], f"changed {name}")
    binding_path = directory / "binding.json"
    if "binding.json" in hashes:
        require(
            digest(binding_path) == hashes["binding.json"], "changed binding"
        )
    binding = json.loads(binding_path.read_bytes())
    require(
        binding["dataset_sha256"] == hashes["dataset.npz"], "wrong dataset"
    )
    meta = binding["split_provenance"]
    if "psd_sha256" in meta:
        require(meta["psd_sha256"] == array_sha256(sample.psd), "PSD mismatch")
    else:
        require(meta["split_sha256"] == inputs_hash, "split mismatch")
    arm = meta.get("arm") or f"rank{meta['pca_rank']}"
    require(arm in ARMS, "unknown arm")
    with np.load(directory / "dataset.npz") as saved:
        require(
            json.loads(str(saved["split_metadata"])) == meta, "wrong metadata"
        )
        require(
            np.array_equal(saved["whitened_cores"], sample.cores),
            "wrong cores",
        )
        for part, key, groups in (
            ("train", "train_sha256", sample.groups[: sample.n_train]),
            ("val", "validation_sha256", sample.groups[sample.n_train :]),
        ):
            rows = saved[part]
            require(rows.shape == (2 * len(groups), 512), "wrong row count")
            require(array_sha256(rows) == binding[key], "signed data mismatch")
            require(
                np.array_equal(saved[part + "_groups"], np.repeat(groups, 2)),
                "wrong group order",
            )
            np.testing.assert_array_equal(rows[::2], -rows[1::2])
            np.testing.assert_allclose(
                rows, normalize(rows), atol=1e-12, rtol=0
            )
        val = saved["val"]

    model = StarccatoVAE(str(directory.resolve() / "blip_vae5"))
    require(
        model.latent_dim == 5
        and model.data_dim == 512
        and model.normalize_decoder_output,
        "unexpected VAE architecture",
    )
    metadata = model._data.artifact_metadata
    packed = metadata["training_data"]
    for key in ("train_sha256", "validation_sha256"):
        require(packed[key] == binding[key], "wrong VAE partitions")
    if "dataset_sha256" in packed:
        require(
            all(packed[key] == value for key, value in binding.items()),
            "wrong VAE binding",
        )
    training = metadata["training"]
    loss = np.mean((decode(model, val) - val) ** 2)
    np.testing.assert_allclose(
        loss,
        training["best_validation_reconstruction_loss"],
        rtol=1e-9,
        atol=1e-12,
    )
    return arm, binding, model, training["training_seed"]


def decode(model, rows):
    return np.asarray(model.generate(model.encode_mean(jnp.asarray(rows))))


def reconstruct(directory, binding, model, rows):
    for width in (5, 8):
        with np.load(directory / f"pca{width}.npz") as saved:
            require(
                json.loads(str(saved["training_data"])) == binding,
                "wrong PCA partitions",
            )
            mean, basis = saved["mean"], saved["basis"]
            require(
                mean.shape == (512,) and basis.shape == (512, width),
                "wrong PCA shape",
            )
            coefficients = (rows - mean) @ np.linalg.pinv(basis).T
            yield f"pca{width}", mean + coefficients @ basis.T
    yield "vae5", decode(model, rows)


def event_mse(output, target):
    return np.mean((output - target) ** 2, axis=1).reshape(-1, 2).mean(axis=1)


def score(sample, directories, inputs_hash, reference=None):
    cores = sample.cores[sample.n_train :]
    psd = sample.psd[sample.n_train :]
    target = signed(normalize(cores))
    spectra = np.repeat(psd, 2, axis=0)
    report = dict(
        train_events=sample.n_train,
        validation_events=len(cores),
        target_sha256=array_sha256(target),
        psd_sha256=array_sha256(psd),
        metric="development shape MSE",
        fits=[],
    )
    if reference is not None:
        require(
            np.array_equal(
                reference["event_ids"], sample.groups[sample.n_train :]
            ),
            "reference order mismatch",
        )
    for directory in directories:
        arm, binding, model, seed = load_fit(directory, sample, inputs_hash)
        strain = arm.startswith("rank")
        rows = (
            signed(normalize(transform(cores, psd, "color")))
            if strain
            else target
        )
        operation = "whiten" if strain else "mask"
        errors = {}
        for name, output in reconstruct(directory, binding, model, rows):
            rendered = normalize(transform(output, spectra, operation))
            errors[name] = event_mse(rendered, target)
            if reference is not None:
                np.testing.assert_allclose(
                    errors[name],
                    reference[f"{arm}_{name}_mse"],
                    atol=1e-10,
                    rtol=0,
                )
        delta = errors["vae5"] - errors["pca8"]
        report["fits"].append(
            dict(
                arm=arm,
                seed=seed,
                mean_mse={
                    name: float(values.mean())
                    for name, values in errors.items()
                },
                vae5_minus_pca8=float(delta.mean()),
                vae5_lower_events=int((delta < 0).sum()),
            )
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser(
        "fit", help="train in a new directory and score"
    )
    replay = actions.add_parser(
        "score", help="replay saved models without fitting"
    )
    for command in (train, replay):
        command.add_argument(
            "--inputs",
            type=Path,
            required=True,
            help="sample NPZ or checked split JSON",
        )
        command.add_argument(
            "--checks", type=Path, help="required only for split JSON"
        )
    train.add_argument("--workspace", type=Path, required=True)
    train.add_argument("--arm", choices=ARMS, default="direct")
    train.add_argument("--epochs", type=int, default=1000)
    train.add_argument("--seed", type=int, default=0)
    replay.add_argument("--models", type=Path, nargs="+", required=True)
    replay.add_argument(
        "--reference", type=Path, help="optional per-event white score NPZ"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    sample = load_sample(args.inputs, args.checks)
    if args.action == "fit":
        directory = args.workspace.resolve()
        fit(sample, directory, args.arm, args.epochs, args.seed)
        directories = [directory]
    else:
        directories = args.models
    inputs_hash = digest(args.inputs)
    if args.action == "score" and args.reference:
        with np.load(args.reference) as reference:
            report = score(sample, directories, inputs_hash, reference)
    else:
        report = score(sample, directories, inputs_hash)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
