"""Build the direct-regression report figures from completed prediction files."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from .report import CONDITIONS, TARGETS, csv_write, metrics


SPLITS = {"random": "Random", "spin_gap": "Spin gap", "inclination_gap": "Inclination gap"}
MODELS = {"cnn": "CNN", "mlp": "MLP", "residual": "Residual CNN", "cnn_shared": "Shared-head CNN"}
CONDITION_NAMES = ("Clean", "Gaussian", "EHT-style")
TARGET_NAMES = ("Spin", "Inclination")
ERROR_LABELS = ("Spin MAE", "Inclination MAE (°)")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#67539E")
SEEDS = (0, 1, 2)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_predictions(source):
    observations, truth = {}, {}
    for split in SPLITS:
        manifests, protocols = set(), set()
        for model in MODELS:
            folder = source / f"archive-{model}" / split
            split_file = folder / "split.csv"
            manifests.add(split_file.read_bytes())
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            protocols.add((config["dataset_sha256"], config["intensity_scale"], tuple(config["seeds"]),
                           config["epochs"], config["patience"]))
            expected = {int(row["id"]): (float(row["spin"]), float(row["inc_deg"]))
                        for row in read_rows(split_file) if row["partition"] == "test"}
            truth[split] = np.array([expected[image_id] for image_id in sorted(expected)])
            groups = {}
            for row in read_rows(folder / "predictions.csv"):
                method = row["method"]
                if method != model and model != "cnn":
                    continue
                seed = int(row["model_seed"]) if row["model_seed"] else None
                key = (method, split, row["train_on"], row["test_on"], seed)
                image_id = int(row["simulation_id"])
                actual = float(row["spin"]), float(row["inclination_deg"])
                if expected.get(image_id) != actual or image_id in groups.setdefault(key, {}):
                    raise ValueError(f"Unexpected or duplicate prediction for {key}, ID {image_id}")
                groups[key][image_id] = float(row["spin_pred"]), float(row["inclination_pred_deg"])
            for key, group in groups.items():
                if group.keys() != expected.keys():
                    raise ValueError(f"Incomplete test predictions for {key}")
                predictions = np.array([group[image_id] for image_id in sorted(expected)])
                if not np.isfinite(predictions).all():
                    raise ValueError(f"Non-finite predictions for {key}")
                observations[key] = predictions
        if len(manifests) != 1 or len(protocols) != 1:
            raise ValueError(f"Models use different split manifests or protocols for {split}")
    return observations, truth


def metric_rows(observations, truth):
    detail, grouped = [], {}
    for (model, split, train, test, seed), values in observations.items():
        residual = values - truth[split]
        absolute = np.abs(residual)
        mae, r2 = metrics(truth[split], values)
        for index, target in enumerate(TARGETS):
            key = dict(model=model, split=split, train_on=train, test_on=test, target=target)
            scores = dict(mae=mae[index], rmse=np.sqrt(np.mean(residual[:, index]**2)),
                          median_ae=np.median(absolute[:, index]), p90_ae=np.percentile(absolute[:, index], 90),
                          bias=residual[:, index].mean(), r2=r2[index])
            detail.append(dict(**key, seed=seed, n_test=len(residual), **scores))
            grouped.setdefault(tuple(key.values()), []).append(scores)
    summary = {}
    for key, rows in grouped.items():
        averages = {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
        averages["mae_seed_min"] = min(row["mae"] for row in rows)
        averages["mae_seed_max"] = max(row["mae"] for row in rows)
        summary[key] = averages
    return detail, summary


def head_contrasts(observations, truth):
    rows = []
    for split, labels in truth.items():
        draws = np.random.default_rng(2026).integers(len(labels), size=(2000, len(labels)))
        for train in CONDITIONS:
            for test in CONDITIONS:
                errors = {
                    model: np.stack([np.abs(observations[model, split, train, test, seed] - labels)
                                     for seed in SEEDS])
                    for model in ("cnn", "cnn_shared")
                }
                delta = errors["cnn_shared"] - errors["cnn"]
                interval = np.percentile(delta.mean(axis=0)[draws].mean(axis=1), [2.5, 97.5], axis=0)
                for idx, target in enumerate(TARGETS):
                    rows.append(dict(split=split, train_on=train, test_on=test, target=target, n_test=len(labels),
                                     dual_mae=errors["cnn"][:, :, idx].mean(),
                                     shared_mae=errors["cnn_shared"][:, :, idx].mean(),
                                     shared_minus_dual_mae=delta[:, :, idx].mean(),
                                     lo95=interval[0, idx], hi95=interval[1, idx],
                                     delta_seed_min=delta[:, :, idx].mean(axis=1).min(),
                                     delta_seed_max=delta[:, :, idx].mean(axis=1).max()))
    return rows


def save(fig, out, name):
    for suffix in ("svg", "png"):
        fig.savefig(out / f"{name}.{suffix}", dpi=220)
    plt.close(fig)


def architecture_figure(summary, out):
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.4), sharey="row", layout="constrained")
    for axis, target in enumerate(TARGETS):
        mae_ticks = (0.002, 0.003, 0.005, 0.01, 0.02, 0.04) if axis == 0 else (0.2, 0.3, 0.5, 1, 2, 3)
        for col, (split, split_label) in enumerate(SPLITS.items()):
            ax = axes[axis, col]
            for idx, model in enumerate(("cnn", "mlp", "residual", "best_baseline")):
                for pos, condition in enumerate(CONDITIONS):
                    if model == "best_baseline":
                        score = min((row for k, row in summary.items()
                                     if k[0] not in MODELS and k[1:] == (split, condition, condition, target)),
                                    key=lambda row: row["mae"])
                    else:
                        score = summary[model, split, condition, condition, target]
                    y = score["mae"]
                    yerr = [[y - score["mae_seed_min"]], [score["mae_seed_max"] - y]]
                    ax.errorbar(pos + (idx - 1.5) * .19, y, yerr=yerr, fmt=("o", "s", "^", "D")[idx],
                                color=COLORS[idx] if idx < 3 else "#444444", capsize=2, ms=5,
                                label=(MODELS.get(model, "Best baseline") if pos == 0 else None))
            ax.set(yscale="log", xticks=range(3), xticklabels=CONDITION_NAMES, xlim=(-.46, 2.46))
            ax.yaxis.set_major_locator(FixedLocator(mae_ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D3D8DF", linestyle=":", linewidth=.65)
            for boundary in (.5, 1.5):
                ax.axvline(boundary, color="#C4CBD4", linewidth=.8, zorder=0)
            if axis == 0:
                ax.set_title(split_label)
            if col == 0:
                ax.set_ylabel(ERROR_LABELS[axis])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    save(fig, out, "direct_architecture_mae")


def transfer_figure(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.7), layout="constrained")
    for ax, target, title, fmt in zip(axes, TARGETS, ERROR_LABELS, (".4f", ".2f")):
        values = np.array([[summary["cnn", "random", train, test, target]["mae"]
                            for test in CONDITIONS] for train in CONDITIONS])
        norm = LogNorm(vmin=values.min(), vmax=values.max())
        im = ax.imshow(values, cmap="Blues", norm=norm)
        for row, col in np.ndindex(values.shape):
            intensity = norm(values[row, col])
            ax.text(col, row, format(values[row, col], fmt), va="center", ha="center",
                    color="white" if intensity > .60 else "#172235",
                    fontweight="bold" if row == col else "normal")
        ax.set(title=title, xlabel="Test input", ylabel="Training input", xticks=range(3),
               yticks=range(3), xticklabels=CONDITION_NAMES, yticklabels=CONDITION_NAMES)
        fig.colorbar(im, ax=ax, shrink=.77)
    save(fig, out, "direct_condition_transfer")


def head_figure(contrasts, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), sharey=True, layout="constrained")
    labels = [f"{name} / {condition}" for name in SPLITS.values() for condition in CONDITION_NAMES]
    for axis, (ax, target) in enumerate(zip(axes, TARGETS)):
        rows = [r for r in contrasts if r["target"] == target and r["train_on"] == r["test_on"]]
        for pos, row in enumerate(rows):
            delta = row["shared_minus_dual_mae"]
            ax.plot([row["lo95"], row["hi95"]], [pos, pos], color=COLORS[pos % 3], lw=1.3)
            ax.plot(delta, pos, "o", color=COLORS[pos % 3], ms=4.5)
        ax.axvline(0, color="#444444", linewidth=1, linestyle="--")
        ax.set(xlabel="Shared − two-head MAE" + (" (°)" if axis else ""), title=TARGET_NAMES[axis],
               yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels) - .4, -.6))
        ax.grid(axis="x", alpha=.22)
    save(fig, out, "direct_head_ablation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    observations, truth = load_predictions(args.source)
    detail, summary = metric_rows(observations, truth)
    contrasts = head_contrasts(observations, truth)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_write(args.out / "direct_metrics_by_seed.csv", detail)
    fields = ("model", "split", "train_on", "test_on", "target")
    csv_write(args.out / "direct_metrics_summary.csv", [dict(zip(fields, key), **row) for key, row in summary.items()])
    csv_write(args.out / "head_ablation.csv", contrasts)
    architecture_figure(summary, args.out)
    transfer_figure(summary, args.out)
    head_figure(contrasts, args.out)


if __name__ == "__main__":
    main()
