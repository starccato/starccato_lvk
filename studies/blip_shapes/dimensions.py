"""Direct-white O3 Blip latent sweep. Run with JAX_ENABLE_X64=true."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from cores import digest, load_sample, require, training_rows
from starccato_jax.data import TrainValData
from starccato_jax.vae import StarccatoVAE
from starccato_jax.vae.config import Config
from starccato_jax.vae.core.io import array_sha256

SPLIT = "f7222fe1c07812d3003bb85e8fcc32b30215b2e82df44227f8426ca9f5d3e82b"
DATA = "f0f0e5eeafd9970ba5308eed2fef6a4db3ca541118e9d3d08b0e09e21750bf1d"
DIRECT = Path("direct-whitened/n1000/direct")
FRESH = (4, 8, 16, 32)
WIDTHS = (2, 3, 4, 5, 8, 12, 16, 32)


def inputs(root):
    require(jax.config.x64_enabled, "enable x64")
    source = root / "input"
    direct = source / DIRECT
    path = direct / "dataset.npz"
    split = source / "n1000/split.json"
    require(
        digest(split) == SPLIT and digest(path) == DATA, "wrong split or preprocessing"
    )
    binding = json.loads((direct / "binding.json").read_bytes())
    require(binding["split_provenance"]["arm"] == "direct", "wrong arm")
    sample = load_sample(split, source / "checks")
    require(
        sample.n_train == 1000 and len(sample.groups) == 1150, "incorrect event count"
    )
    train, val, _ = training_rows(sample, "direct")
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["whitened_cores"], sample.cores)
        groups = np.repeat(sample.groups, 2)
        np.testing.assert_array_equal(saved["train_groups"], groups[:2000])
        np.testing.assert_array_equal(saved["val_groups"], groups[2000:])
        np.testing.assert_allclose(saved["train"], train, atol=1e-12, rtol=0)
        np.testing.assert_allclose(saved["val"], val, atol=1e-12, rtol=0)
        data = TrainValData(
            train=jnp.asarray(saved["train"]), val=jnp.asarray(saved["val"])
        )
    for field, rows in [("train", data.train), ("validation", data.val)]:
        require(array_sha256(rows) == binding[field + "_sha256"], "row hash mismatch")
    require(
        len(np.unique(np.vstack((data.train, data.val)), axis=0)) == 2300,
        "duplicate waveforms",
    )
    return data, sample, binding


def config_for(root, data, width, seed):
    source = root / "input" / DIRECT
    with h5py.File(source / "blip_vae5/model.h5") as f:
        template = json.loads(f["config"][()])
    with patch.object(TrainValData, "load", return_value=data):
        config = Config(
            dataset="dataset.npz",
            train_fraction=1000 / 1150,
            latent_dim=width,
            seed=seed,
            data_seed=0,
            epochs=1000,
            batch_size=64,
        )
    require(
        config.data is data
        and asdict(config)
        == dict(template, latent_dim=width, seed=seed, dataset="dataset.npz"),
        "configuration drift",
    )
    return config


def location(root, width, seed):
    if width in FRESH:
        return root / f"fits/vae{width}/seed{seed}"
    if width == 5 and seed == 0:
        return root / "input" / DIRECT / "blip_vae5"
    return root / f"input/rank-sweep/fits/vae{width}/seed{seed}"


def train(root, seed):
    data, _, _ = inputs(root)
    print("Verified all 1150 input events", flush=True)
    for width in FRESH:
        dest = location(root, width, seed)
        if (dest / "complete.json").exists():
            require(
                digest(dest / "model.h5")
                == json.loads((dest / "complete.json").read_bytes())["sha256"],
                "changed weights",
            )
            continue
        dest.mkdir(parents=True, exist_ok=False)
        config = config_for(root, data, width, seed)
        start = time.monotonic()
        print("Starting", width, seed, flush=True)
        StarccatoVAE.train(str(dest.resolve()), config=config)
        info = {
            "seconds": time.monotonic() - start,
            "sha256": digest(dest / "model.h5"),
            "config": asdict(config),
        }
        (dest / "complete.json").write_text(json.dumps(info, indent=2))
        print("Completed", width, seed, info["seconds"], flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", choices=range(3), type=int)
    args = parser.parse_args()
    train(args.root, args.seed)
