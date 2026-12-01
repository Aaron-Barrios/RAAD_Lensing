"""Score extrapolation predictions and produce a matched comparison by rectangle."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .alignment import expected_alignment, load_arrays
from .autoencoder_report import plt, save_figure
from .extrapolation_challenge import DETERMINISTIC, NEURAL, OFFSETS
from .report import csv_write


LABELS = {
    "cnn_60": "Direct CNN · 60 epochs", "cnn_300": "Direct CNN · 300 epochs", "joint_60": "Joint U-Net · λ=0.1",
    "feature_mlp": "Inverse feature MLP", "thin_plate": "Thin-plate search", "quadratic": "Quadratic search",
    "forward_mlp": "Neural forward search", "forward_tangent": "Neural forward · tangent",
}
COLORS = {
    "cnn_60": "#687586", "cnn_300": "#26384b", "joint_60": "#b64e4b", "feature_mlp": "#a47522",
    "thin_plate": "#007d82", "quadratic": "#618b42", "forward_mlp": "#5166a9", "forward_tangent": "#7756a7",
}
TARGETS = ("spin", "inclination_deg")
COMPARISONS = [(method, "thin_plate") for method in NEURAL + ("quadratic",)] + [
    ("cnn_300", "cnn_60"), ("forward_tangent", "forward_mlp"), ("feature_mlp", "cnn_300"),
]


def split_results(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    keys = expected_alignment(folder, config)
    data = load_arrays(folder / "targets.npz", keys)
    y, val_y = data["test_targets"], data["validation_targets"]
    with (folder / "split.csv").open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    for partition, values in (("test", y), ("validation", val_y)):
        np.testing.assert_array_equal(values, [[float(row[k]) for k in ("spin", "inc_deg")]
                                              for row in manifest if row["partition"] == partition])
    np.testing.assert_array_equal(data["grid"], np.column_stack(np.divmod(keys["test_ids"], 25)))
    low, high = np.asarray(config["physical_bounds"])
    group_values = data["groups"]
    outside = np.where(y < low, -1, np.where(y > high, 1, 0))
    masks = {group: group_values == group for group in np.unique(group_values)}
    for spin_side, spin in (("low", -1), ("high", 1)):
        for inc_side, inc in (("low", -1), ("high", 1)):
            masks[f"far_both_{spin_side}_{inc_side}"] = masks["far_both"] & (outside[:, 0] == spin) & (outside[:, 1] == inc)
    masks["all"] = np.ones(len(y), dtype=bool)
    scores, comparisons, errors, mean_predictions = [], [], {}, {}
    name = config["rectangle"]
    span = high - low

    for method in LABELS:
        errors[method], mean_predictions[method] = [], []
        for seed in (None,) if method in DETERMINISTIC else config["seeds"]:
            stem = method if seed is None else f"{method}_{seed}"
            payload = load_arrays(folder / f"{stem}.npz", keys)
            pred, val_pred = (payload[k] for k in ("predictions", "validation_predictions"))
            if (pred.shape != (len(keys["test_observations"]), *y.shape) or
                val_pred.shape != (len(keys["validation_observations"]), *val_y.shape) or
                not (np.isfinite(pred).all() and np.isfinite(val_pred).all())):
                raise ValueError(f"Invalid prediction tensors in {stem}")
            if method in ("thin_plate", "quadratic", "forward_mlp", "forward_tangent"):
                if np.any((pred < -1e-12) | (pred > np.array([1., 90.]) + 1e-12)):
                    raise ValueError(f"Search exceeded its physical domain in {stem}")
            absolute = np.abs(pred - y).mean(axis=0)
            errors[method].append(absolute)
            mean_predictions[method].append(pred.mean(axis=0))
            validation = np.abs(val_pred - val_y).mean(axis=(0, 1))
            crosses = np.where(outside == -1, pred < low, pred > high)
            for group, mask in masks.items():
                def fraction(axis):
                    sites = mask & (outside[:, axis] != 0)
                    return float(crosses[:, sites, axis].mean()) if sites.any() else ""

                crossed = [fraction(axis) for axis in range(2)]
                mean = absolute[mask].mean(axis=0)
                bias = (pred[:, mask] - y[mask]).mean(axis=(0, 1))
                scores.append(dict(rectangle=name, method=method, seed=seed, group=group, n_ids=int(mask.sum()),
                                   spin_mae=mean[0], inclination_mae_deg=mean[1], spin_bias=bias[0],
                                   inclination_bias_deg=bias[1], spin_face_crossed=crossed[0],
                                   inclination_face_crossed=crossed[1], validation_spin_mae=validation[0],
                                   validation_inclination_mae_deg=validation[1], validation_normalized_mae=(validation/span).sum()))

    for method, reference in COMPARISONS:
        for group in ("in_range", "far_spin", "far_inclination", "far_both"):
            mask = masks[group]
            delta = (np.asarray(errors[method]) - np.asarray(errors[reference]))[:, mask]
            averaged = delta.mean(axis=0)
            draw = np.random.default_rng(20261127).integers(mask.sum(), size=(3000, mask.sum()))
            interval = np.percentile(averaged[draw].mean(axis=1), [2.5, 97.5], axis=0)
            for axis, target in enumerate(TARGETS):
                comparisons.append(dict(rectangle=name, group=group, method=method, reference=reference, target=target,
                                        n_ids=int(mask.sum()), mean_delta=averaged[:, axis].mean(),
                                        id_lo95=interval[0, axis], id_hi95=interval[1, axis],
                                        seed_delta_min=delta[:, :, axis].mean(axis=1).min(),
                                        seed_delta_max=delta[:, :, axis].mean(axis=1).max()))

    summary = dict(y=y, low=low, high=high, masks=masks,
                   estimates={name: np.mean(preds, axis=0) for name, preds in mean_predictions.items()})
    return scores, comparisons, summary


def figures(scores, panels, out):
    fig, axes = plt.subplots(len(panels), 2, figsize=(10.8, 3.2 * len(panels)), squeeze=False, layout="constrained")
    methods = tuple(LABELS)
    for row, rectangle in zip(axes, panels):
        for ax, metric, label in zip(row, ("spin_mae", "inclination_mae_deg"), ("Spin MAE", "Inclination MAE (°)")):
            points = [[r[metric] for r in scores if r["group"] == "far_both" and
                       r["rectangle"] == rectangle and r["method"] == method] for method in methods]
            for i, (method, values) in enumerate(zip(methods, points)):
                ax.hlines(i, min(values), max(values), color=COLORS[method], linewidth=2)
                ax.scatter(np.mean(values), i, color=COLORS[method], s=35, zorder=3)
                ax.annotate(f"{np.mean(values):.3f}" if metric == "spin_mae" else f"{np.mean(values):.2f}",
                            (max(values), i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
            ax.set(yticks=range(len(methods)), yticklabels=[LABELS[m] for m in methods] if ax is row[0] else [],
                   xlabel=label, title=rectangle.title() + " rectangle", xlim=(0, 1.22 * max(map(max, points))))
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.24)
            ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Prediction far outside both training axes", fontsize=16, fontweight="bold")
    fig.supxlabel("Lines show the range across three neural seeds. Thin-plate and quadratic fits are deterministic.", fontsize=9)
    save_figure(fig, out, "far_both_comparison")

    methods = ("thin_plate", "forward_mlp", "forward_tangent", "cnn_300")
    fig, axes = plt.subplots(len(panels), 2, figsize=(10.5, 3.35 * len(panels)), squeeze=False, layout="constrained")
    for row, (name, panel) in zip(axes, panels.items()):
        y, lo, hi = panel["y"], panel["low"], panel["high"]
        keep = panel["masks"]["far_both"]
        for i, (ax, label) in enumerate(zip(row, ("Spin", "Inclination (°)"))):
            ax.axvspan(lo[i], hi[i], color="#dbe3ea", alpha=.56)
            bounds = (0, 1) if i == 0 else (0, 90)
            ax.plot(bounds, bounds, color="#2c3540", linewidth=.8)
            for method in methods:
                ax.scatter(y[keep, i], panel["estimates"][method][keep, i], s=11, alpha=.54,
                           label=LABELS[method], color=COLORS[method])
            ax.set(title=f"{name.title()} · {label}", xlabel=f"True {label.lower()}", ylabel=f"Predicted {label.lower()}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Observed extrapolation by target and side", fontsize=16, fontweight="bold")
    save_figure(fig, out, "far_both_predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rectangle", choices=OFFSETS, nargs="+", default=list(OFFSETS))
    args = parser.parse_args()
    if len(set(args.rectangle)) != len(args.rectangle):
        parser.error("Rectangle names must be distinct.")
    args.out.mkdir(parents=True, exist_ok=True)
    scores, comparisons, panels = [], [], {}
    for name in args.rectangle:
        a, b, panels[name] = split_results(args.source / name)
        scores.extend(a)
        comparisons.extend(b)
    csv_write(args.out / "prediction_metrics.csv", scores)
    csv_write(args.out / "paired_differences.csv", comparisons)
    figures(scores, panels, args.out)


if __name__ == "__main__":
    main()
