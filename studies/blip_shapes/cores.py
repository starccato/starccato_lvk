"""Fixed event partitions and full-grid transforms for the Blip study."""

import hashlib
import json
import operator
from dataclasses import dataclass

import numpy as np

RATE = 4096
LENGTH = 4 * RATE
DF = RATE / LENGTH
CORE = slice(LENGTH // 2 - 256, LENGTH // 2 + 256)
ARMS = {"direct": 0, "white8": 8, "rank8": 8, "rank24": 24}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Sample:
    cores: np.ndarray
    psd: np.ndarray
    groups: np.ndarray
    n_train: int

    def __post_init__(self):
        count = len(self.cores)
        require(0 < self.n_train < count, "empty partition")
        require(
            self.groups.shape == (count,)
            and self.groups.dtype.kind == "U"
            and len(set(self.groups)) == count
            and all(group.strip() for group in self.groups),
            "expected one unique string group per event",
        )
        require(
            self.cores.shape == (count, 512)
            and self.cores.dtype == np.float64
            and np.isfinite(self.cores).all()
            and (self.cores[:, 256] > 0).all()
            and (self.cores.std(axis=1) > 0).all(),
            "invalid positive-aligned cores",
        )
        require(
            self.psd.shape == (count, LENGTH // 2 + 1)
            and self.psd.dtype == np.float64
            and (self.psd > 0).all(),
            "expected positive likelihood PSDs with +inf outside mask",
        )
        freq = np.fft.rfftfreq(LENGTH, 1 / RATE)
        keep = np.isfinite(self.psd)
        require(
            (keep.sum(axis=1) > 1800).all()
            and not keep[:, (freq < 300) | (freq > 800)].any(),
            "invalid 300–800 Hz mask",
        )


def load_sample(inputs, checks):
    if checks is None:
        with np.load(inputs) as saved:
            return Sample(
                saved["cores"],
                saved["psd"],
                saved["groups"],
                operator.index(saved["n_train"].item()),
            )

    split = json.loads(inputs.read_bytes())
    groups, cores, spectra = [], [], []
    for part in ("train", "val"):
        for row in split[part]:
            stem = f"{row['era']}_{row['ifo']}_{row['row']}"
            require("/" not in stem and "\\" not in stem, "invalid check name")
            receipt = checks / (stem + ".json")
            source = checks / (stem + ".npz")
            require(digest(receipt) == row["check"], "check digest mismatch")
            info = json.loads(receipt.read_bytes())
            require(
                row["part"] == part
                and info["status"] == "pass"
                and info["event_id"] == row["event_id"]
                and digest(source) == info["core_sha256"],
                "invalid check or core digest",
            )
            groups.append(row["event_id"])
            with np.load(source) as saved:
                cores.append(saved["core"])
                spectra.append(saved["psd"])
    return Sample(
        np.stack(cores),
        np.stack(spectra),
        np.array(groups),
        len(split["train"]),
    )


def normalize(rows):
    centered = rows - rows.mean(axis=1, keepdims=True)
    rms = centered.std(axis=1, keepdims=True)
    require(np.isfinite(rms).all() and (rms > 0).all(), "invalid waveform RMS")
    return centered / rms


def signed(rows):
    return np.stack((rows, -rows), axis=1).reshape(-1, 512)


def transform(rows, psd, operation):
    """Pad and crop at the same center. No taper or physical amplitude fit."""
    require(len(rows) == len(psd), "one spectrum per waveform required")
    result = np.empty_like(rows)
    for start in range(0, len(rows), 64):
        block = slice(start, start + 64)
        padded = np.zeros((len(rows[block]), LENGTH))
        padded[:, CORE] = rows[block]
        spectrum = np.fft.rfft(padded)
        noise = psd[block]
        keep = np.isfinite(noise)
        spectrum[~keep] = 0
        if operation == "color":
            spectrum[keep] *= np.sqrt(noise[keep] / (4 * DF)) * RATE
        elif operation == "whiten":
            spectrum[keep] /= np.sqrt(noise[keep] / (4 * DF)) * RATE
        else:
            require(operation == "mask", "unknown transform")
        result[block] = np.fft.irfft(spectrum)[:, CORE]
    return result


def training_rows(sample, arm):
    rows = sample.cores
    count = sample.n_train
    rank = ARMS[arm]
    if rank:
        mean = rows[:count].mean(axis=0)
        _, _, vectors = np.linalg.svd(rows[:count] - mean, full_matrices=False)
        basis = vectors[:rank]
        rows = mean + (rows - mean) @ basis.T @ basis
    if arm.startswith("rank"):
        rows = transform(rows, sample.psd, "color")
    scale = float(signed(rows[:count]).std())
    require(np.isfinite(scale) and scale > 0, "invalid training scale")
    rows = normalize(rows / scale)
    return signed(rows[:count]), signed(rows[count:]), scale
