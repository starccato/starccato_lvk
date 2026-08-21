"""Does blip-v2 need MORE O3a training cores, or is 213 already enough?

Phase 1 trained on 213 real O3a cores against a plan that targeted ~400 per
detector, so "fetch more" is the obvious lever to reach for. This measures
whether it would buy anything before spending a day of cluster time on it.

The test is a learning curve on held-out data: fit a PCA basis on N randomly
drawn O3a cores and use it to reconstruct O3b cores the basis has never seen,
for increasing N. If the curve has flattened well before N=213, the population
is already saturated at the resolution a 5-dimensional model can express and
more of the same data cannot help; if it is still climbing at 213, it can.

PCA rather than retraining the VAE at each N because it is the same diagnostic
the rebuild plan used to settle z=5 (leave-one-out linear reconstruction, flat
in k: 0.894 at k=3, 0.907 at k=15), so the numbers sit on a comparable footing
-- and because a linear basis of rank k is a lower bound on what a VAE with
z=k can represent. A flat PCA curve is therefore strong evidence that the
nonlinear model is not data-starved either.

Reported at k=5 (matching the decoder's latent dimension) and k=8 (the
denoising rank the training set is built with).

    ./.venv/bin/python studies/blip_data_scaling.py \
        --train-l1 <o3a L1 dir> --train-h1 <o3a H1 dir> \
        --test-l1 <o3b L1 dir> --test-h1 <o3b H1 dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from build_blip_training_set import collect_cores

N_REPEATS = 20  # random draws per N, to average out which cores are chosen


def _match(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised inner product -- the same similarity the FF study maximises."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def learning_curve(train: np.ndarray, test: np.ndarray, ks: list[int],
                   sizes: list[int], seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for k in ks:
        rows = {}
        for n in sizes:
            if n < k + 1:
                continue
            scores = []
            for _ in range(N_REPEATS):
                idx = rng.choice(len(train), size=n, replace=False)
                sub = train[idx]
                mean = sub.mean(axis=0)
                _, _, vt = np.linalg.svd(sub - mean, full_matrices=False)
                basis = vt[:k]
                recon = mean + (test - mean) @ basis.T @ basis
                scores.append(np.median([_match(t, r) for t, r in zip(test, recon)]))
            rows[n] = (float(np.mean(scores)), float(np.std(scores)))
        out[f"k={k}"] = rows
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-l1", type=Path, required=True)
    p.add_argument("--train-h1", type=Path, required=True)
    p.add_argument("--test-l1", type=Path, required=True)
    p.add_argument("--test-h1", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    train = (collect_cores(args.train_l1, "L1", "O3a")
             + collect_cores(args.train_h1, "H1", "O3a"))
    test = (collect_cores(args.test_l1, "L1", "O3b")
            + collect_cores(args.test_h1, "H1", "O3b"))
    tr = np.array([c["core_wh"] for c in train])
    te = np.array([c["core_wh"] for c in test])
    print(f"\ntrain (O3a): {tr.shape[0]} cores;  test (O3b, held out): {te.shape[0]} cores")

    sizes = [n for n in (10, 25, 50, 75, 100, 150, 200, tr.shape[0]) if n <= tr.shape[0]]
    sizes = sorted(set(sizes))
    curve = learning_curve(tr, te, ks=[5, 8], sizes=sizes)

    for kk, rows in curve.items():
        print(f"\n  held-out O3b reconstruction, basis fit on N O3a cores  [{kk}]")
        print(f"    {'N':>6} {'match':>8} {'sd':>7}   {'gain vs prev':>12}")
        prev = None
        for n, (m, sd) in rows.items():
            gain = "" if prev is None else f"{m - prev:+.4f}"
            print(f"    {n:6d} {m:8.4f} {sd:7.4f}   {gain:>12}")
            prev = m

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"n_train": int(tr.shape[0]), "n_test": int(te.shape[0]), "curve": curve},
            indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
