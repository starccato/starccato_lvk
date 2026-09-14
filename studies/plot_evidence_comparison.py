"""Standalone scientific comparison plots from checkpointed results."""

import argparse, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
a = p.parse_args()
data = json.loads((a.directory / "comparison.json").read_text())
rows = data["rows"]
cases = list(dict.fromkeys(r["case"] for r in rows))
methods = [
    ("vae", "reference"),
    ("vae", "importance"),
    ("linear", "reference"),
    ("vae", "importance_reference_pilot"),
]
labels = [
    "VAE: candidate NS reference",
    "VAE: pilot + importance",
    "Linear Gaussian: analytic coefficients + NS",
    "VAE: reference pilot + importance",
]
colors = ["#4c566a", "#0072b2", "#d55e00", "#009e73"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for mi, ((model, method), label, col) in enumerate(
    zip(methods, labels, colors)
):
    for ci, case in enumerate(cases):
        selected = [
            r
            for r in rows
            if r["case"] == case
            and r["model"] == model
            and r["method"] == method
            and r["complete"]
        ]
        for ri, r in enumerate(selected):
            x = ci + (mi - 1.5) * 0.17 + (ri - (len(selected) - 1) / 2) * 0.04
            axes[0].errorbar(
                x,
                r["lnBCR"],
                yerr=r["nominal_lnBCR_error"],
                fmt="o" if r.get("diagnostic_passed", False) else "x",
                color=col,
                ms=4,
                capsize=2,
                label=label if ci == 0 and ri == 0 else None,
            )
            axes[1].plot(
                x,
                r["seconds_including_setup"],
                "o" if r.get("diagnostic_passed", False) else "x",
                color=col,
                ms=4,
            )
axes[0].set_yscale("symlog", linthresh=1)
axes[0].set_ylabel("ln BCR (symlog scale)")
axes[0].axhline(0, color=".7", lw=0.8)
axes[1].set_yscale("log")
axes[1].set_ylabel("Setup + integration / s")
axes[1].axhline(60, color=".7", lw=0.8, ls="--")
for ax in axes:
    ax.set_xticks(range(len(cases)), cases, rotation=40, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=7, loc="best")
fig.savefig(a.directory / "comparison.png", dpi=180)
fig.savefig(a.directory / "comparison.pdf")
plt.close(fig)
