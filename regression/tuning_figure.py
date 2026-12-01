"""Plot the CNN optimizer screen and long-run validation learning curves."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

from .publication import CONDITIONS, CONDITION_NAMES, plt, read_rows, save
from .report import csv_write


def final_validation_table(trials):
    grouped = {}
    for row in trials:
        if row["stage"] == "final":
            key = (row["condition"], row["schedule"], float(row["learning_rate"]), float(row["weight_decay"]))
            grouped.setdefault(key, []).append(row)
    table = []
    for condition in CONDITIONS:
        rows = []
        for (domain, schedule, lr, decay), group in grouped.items():
            if condition != domain:
                continue
            if sorted(int(row["seed"]) for row in group) != [0, 1, 2]:
                raise ValueError(f"Expected three matched seeds for {condition}, {schedule}, {lr}, {decay}")
            rows.append(dict(condition=condition, schedule=schedule, learning_rate=lr, weight_decay=decay,
                             val_mse=float(np.mean([float(row["validation_loss"]) for row in group])),
                             best_epoch_min=min(int(row["best_epoch"]) for row in group),
                             best_epoch_max=max(int(row["best_epoch"]) for row in group)))
        table.extend(dict(**row, validation_rank=rank) for rank, row in enumerate(
            sorted(rows, key=lambda row: (row["val_mse"], row["schedule"], row["learning_rate"], row["weight_decay"])), 1))
    return table


def figure(source, out, extension=None):
    trials = read_rows(source / "trials.csv")
    selected = json.loads((source / "selected.json").read_text(encoding="utf-8"))
    families = {"constant": ("Constant", "#0072B2", "o"), "step": ("Step decay", "#D55E00", "s"),
                "cosine": ("Cosine decay", "#009E73", "^"), "warm_cosine": ("Warmup + cosine", "#67539E", "D")}
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.8), layout="constrained")
    for col, (condition, name) in enumerate(zip(CONDITIONS, CONDITION_NAMES)):
        ax = axes[0, col]
        for schedule, (label, color, marker) in families.items():
            rows = [r for r in trials if r["stage"] == "screen" and r["condition"] == condition
                    and r["schedule"] == schedule]
            ax.plot([float(r["learning_rate"]) for r in rows], [float(r["validation_loss"]) for r in rows],
                    marker=marker, ms=4, color=color, lw=1, label=label)
        ax.set(title=name, xlabel="Peak learning rate · 40-epoch screen", xscale="log", yscale="log")
        ax.xaxis.set_major_locator(FixedLocator([.0003, .001, .003, .01]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))

        ax = axes[1, col]
        choice = selected[condition]
        control = dict(schedule="constant", learning_rate=.001, weight_decay=.0001)
        arms = [(control, "Original optimizer, extended", "#666666")]
        if choice != control:
            arms.append((choice, "210-epoch selection", "#0072B2"))
        for parameters, label, color in arms:
            curves = []
            for row in trials:
                if row["stage"] != "final" or row["condition"] != condition:
                    continue
                if any((float(row[key]) if isinstance(value, float) else row[key]) != value
                       for key, value in parameters.items()):
                    continue
                record = json.loads((source / "trials" / row["history"]).read_text(encoding="utf-8"))
                best_so_far = np.minimum.accumulate([point["validation_loss"] for point in record["history"]])
                curves.append(best_so_far)
            if len(curves) != 3:
                raise ValueError(f"Expected three final curves for {condition}, {parameters}")
            length = max(map(len, curves))
            # After early stopping, the retained validation checkpoint stays fixed.
            values = np.array([np.pad(curve, (0, length - len(curve)), mode="edge") for curve in curves])
            epochs = np.arange(1, length + 1)
            ax.fill_between(epochs, values.min(axis=0), values.max(axis=0), color=color, alpha=.15)
            ax.plot(epochs, np.median(values, axis=0), color=color, lw=1.4, label=label)
        cap = 450
        if condition == "clean" and extension is not None:
            curves = [np.minimum.accumulate([point["validation_loss"] for point in json.loads(
                (extension / f"seed_{seed}.json").read_text(encoding="utf-8"))["history"]]) for seed in range(3)]
            cap = 750
            values = np.array([np.pad(curve, (0, cap - len(curve)), mode="edge") for curve in curves])[:, 449:]
            epochs = np.arange(450, cap + 1)
            ax.fill_between(epochs, values.min(axis=0), values.max(axis=0), color="#0072B2", alpha=.15)
            ax.plot(epochs, np.median(values, axis=0), color="#0072B2", lw=1.4, linestyle="--",
                    label="Clean warmup extension")
        ax.set(xlabel="Epoch · long fits", yscale="log", xlim=(1, cap))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        for row in range(2):
            axes[row, col].set_axisbelow(True)
            axes[row, col].grid(axis="y", color="#D3D8DF", linestyle=":", linewidth=.65,
                                 which="both" if row == 0 else "major")
    axes[0, 0].set_ylabel("Best validation MSE")
    axes[1, 0].set_ylabel("Best validation MSE so far")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "cnn_optimizer_search")
    csv_write(out / "cnn_final_validation.csv", final_validation_table(trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extension", type=Path, help="Optional clean validation-budget extension")
    args = parser.parse_args()
    figure(args.source, args.out, args.extension)
