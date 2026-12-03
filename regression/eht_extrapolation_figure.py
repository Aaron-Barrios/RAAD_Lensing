"""Plot the far-both held-out EHT-style extrapolation errors."""

import argparse
from pathlib import Path

import numpy as np

from .publication import plt, read_rows, save
from .report import TARGETS


METHODS = {
    "cnn": ("Direct CNN", "#455063"),
    "thin_plate_bounded": ("Spline inversion (bounded)", "#8E99A8"),
    "thin_plate": ("Spline inversion (extended)", "#009E73"),
    "neural_forward": ("Neural grid search (extended)", "#0072B2"),
    "neural_tangent": ("Neural grid search (tangent)", "#9B5597"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.5), sharex="col", layout="constrained")
    for row, rectangle in enumerate(("central", "shifted")):
        scores = read_rows(args.source / rectangle / "scores.csv")
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            for position, (method, (label, color)) in enumerate(METHODS.items()):
                values = [float(r["mae"]) for r in scores if r["method"] == method
                          and r["target"] == target and r["region"] == "far_both"]
                ax.hlines(position, min(values), max(values), color=color, lw=1.6)
                ax.plot(np.mean(values), position, "o", color=color, ms=5)
            ax.set(yticks=range(len(METHODS)), yticklabels=[label for label, _ in METHODS.values()] if col == 0 else [],
                   title=f"{rectangle.title()} training rectangle", ylim=(len(METHODS) - .4, -.6))
            ax.set_axisbelow(True)
            ax.grid(axis="x", linestyle=":", color="#CBD3DD")
            if row == 1:
                ax.set_xlabel("Spin MAE" if col == 0 else "Inclination MAE (°)")
    for ax in axes[0]:
        ax.set_xlim(left=0)
    save(fig, args.out, "eht_far_both_mae")


if __name__ == "__main__":
    main()
