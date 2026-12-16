"""Plot one training seed across CLI score reports on a common target."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from cores import require

STYLES = {
    "direct": ("Direct white", "#007794", "o"),
    "white8": ("White R8", "#88529e", "s"),
    "rank8": ("Strain R8", "#c54c1b", "^"),
    "rank24": ("Strain R24", "#926807", "D"),
}


def plot(reports, cohort):
    values = {}
    targets, seeds = set(), set()
    for row in reports:
        targets.add(
            (row["target_sha256"], row["psd_sha256"], row["validation_events"])
        )
        for fit in row["fits"]:
            seeds.add(fit["seed"])
            key = (fit["arm"], row["train_events"])
            require(key not in values, "duplicate fit")
            values[key] = fit["mean_mse"]
    require(
        len(targets) == len(seeds) == 1,
        "need identical targets, PSDs and seed",
    )
    sizes = sorted({size for arm, size in values})
    ink, quiet = "#162d43", "#496175"
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True)
    fig.subplots_adjust(
        left=0.095, right=0.96, top=0.69, bottom=0.24, wspace=0.12
    )
    fig.text(
        0.06,
        0.92,
        "Blip shape error on one noisy white target",
        size=20,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.06,
        0.86,
        f"{targets.pop()[2]} validation events   /   {cohort}   /   Seed {seeds.pop()}   /   Lower is better",
        color=quiet,
        size=12,
    )
    for axis, model in zip(axes, ("pca5", "pca8", "vae5")):
        for arm, (label, color, marker) in STYLES.items():
            if not any((arm, size) in values for size in sizes):
                continue
            errors = [values.get((arm, size), {}).get(model) for size in sizes]
            axis.plot(
                sizes,
                errors,
                marker=marker,
                label=label,
                color=color,
                lw=2,
                ms=7,
            )
        axis.set_title(model.upper(), weight="bold", color=ink, pad=12)
        axis.set_xticks(sizes, [f"{size:,}" for size in sizes])
        axis.margins(x=0.1, y=0.10)
        axis.tick_params(length=0, pad=7, colors=quiet)
        axis.spines[:].set_visible(False)
        axis.grid(color="#e5edf1")
    axes[0].set_ylabel("Mean sign-averaged MSE", color=ink, size=11)
    axes[1].set_xlabel("Training events", color=ink, size=11, labelpad=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.05, 0.835),
        ncol=4,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.06,
        0.08,
        "R denotes training projection rank. Missing points indicate unavailable fits. Strain models also incur domain conversion error.",
        color=quiet,
        size=10,
    )
    fig.text(
        0.06,
        0.035,
        "Development shape metric, not ROC. Training composition can change with size.",
        color=ink,
        size=10,
        weight="bold",
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument(
        "--cohort", required=True, help="short validation population label"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    figure = plot(
        [json.loads(path.read_bytes()) for path in args.reports], args.cohort
    )
    with args.output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=160)
