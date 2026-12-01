"""Score matched EHT/restored CNN fits and export comparison figures."""

import argparse
from pathlib import Path

import numpy as np

from .alignment import expected_alignment, load_arrays
from .autoencoder_report import (PowerNorm, load_split, physical_diagnostics, plt, reconstruction_metrics,
                                 save_figure)
from .data import SPLIT_NAMES
from .eht_restoration import VIEWS
from .report import TARGETS, csv_write, metrics


LABELS = dict(random="Random holdout", spin_gap="Spin gap", inclination_gap="Inclination gap")


def paired_changes(raw, restored):
    """Absolute-error inputs have axes seed, simulation, and target."""
    delta = restored - raw
    per_id = delta.mean(axis=0)
    indices = np.random.default_rng(20261128).integers(len(per_id), size=(4000, len(per_id)))
    low, high = np.percentile(per_id[indices].mean(axis=1), [2.5, 97.5], axis=0)
    return per_id.mean(axis=0), low, high, delta.mean(axis=1)


def score_split(path):
    config, observations = load_split(path)
    keys = expected_alignment(path, config)
    truth, val_truth = observations["targets"], observations["validation_targets"]
    scores, predictions, changes, quality, physical = [], [], [], [], []
    errors = {view: [] for view in VIEWS}
    split = config["split"]

    for train_index, train_view in enumerate(VIEWS):
        for seed in config["seeds"]:
            saved = load_arrays(path / f"{train_view}_{seed}.npz", keys)
            estimate, val = (saved[k] for k in ("predictions", "validation_predictions"))
            if (estimate.shape != (2, *truth.shape) or val.shape != (2, *val_truth.shape) or
                not (np.isfinite(estimate).all() and np.isfinite(val).all())):
                raise ValueError(f"Unexpected prediction tensor for {split} {train_view} seed {seed}")
            errors[train_view].append(np.abs(estimate[train_index] - truth))
            for test_view, values in zip(VIEWS, estimate):
                mae, r2 = metrics(truth, values)
                key = dict(split=split, train_view=train_view, test_view=test_view, seed=seed)
                scores.extend(dict(**key, target=target, n_ids=len(truth), mae=error, r2=variance)
                              for target, error, variance in zip(TARGETS, mae, r2))
                predictions.extend(dict(**key, simulation_id=sid, spin=a, inclination_deg=i,
                                        spin_pred=aa, inclination_pred_deg=ii)
                                   for sid, (a, i), (aa, ii) in zip(observations["ids"], truth, values))

    mean, low, high, seed_delta = paired_changes(np.asarray(errors["eht"]), np.asarray(errors["restored"]))
    for axis, target in enumerate(TARGETS):
        raw, restored = (np.mean(errors[view], axis=(0, 1))[axis] for view in VIEWS)
        changes.append(dict(split=split, target=target, n_ids=len(truth), n_seeds=len(config["seeds"]),
                            eht_mae=raw, restored_mae=restored, delta_mae=mean[axis], id_lo95=low[axis],
                            id_hi95=high[axis], seed_delta_min=seed_delta[:, axis].min(),
                            seed_delta_max=seed_delta[:, axis].max()))

    for view, pixels in zip(VIEWS, observations["inputs"]):
        by_id = reconstruction_metrics(observations["clean"], pixels)
        quality.extend(dict(split=split, view=view, simulation_id=sid, **{k: v[j] for k, v in by_id.items()})
                       for j, sid in enumerate(observations["ids"]))
        physical.append(dict(split=split, view=view,
                             **physical_diagnostics(restoration=pixels[None], clean=observations["clean"])))
    return scores, predictions, changes, quality, physical, observations


def prediction_figure(rows, splits, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.9), layout="constrained")
    fig.suptitle("Does EHT image restoration help the CNN?", fontsize=16, fontweight="bold")
    for ax, target, title in zip(axes, TARGETS, ("Spin MAE change", "Inclination MAE change (°)")):
        shown = [r for r in rows if r["target"] == target]
        ax.axvline(0, color="#52616d", linestyle="--", linewidth=1)
        for row_index, r in enumerate(shown):
            color = "#007d82" if r["delta_mae"] < 0 else "#b34242"
            ax.hlines(row_index, r["id_lo95"], r["id_hi95"], color=color, linewidth=2)
            ax.scatter(r["delta_mae"], row_index, c=color, s=43, zorder=3)
        ax.set(yticks=range(len(splits)), yticklabels=[LABELS[s] for s in splits], xlabel=title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.24)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.supxlabel("Restored minus raw EHT-style input. Negative favors restoration. Bars show paired 95% ID intervals.",
                  fontsize=9)
    save_figure(fig, out, "eht_cnn_mae_differences")


def example_figure(observations, split, out):
    raw, restored = observations["inputs"]
    clean = observations["clean"]
    targets = observations["targets"]
    order = np.argsort(targets[:, 1], kind="stable")
    examples = order[np.rint(np.asarray([.15, .5, .85]) * (len(order) - 1)).astype(int)]
    vmax = max(float(array[examples].max()) for array in (raw, restored, clean))
    bound = max(float(np.abs(restored[examples] - clean[examples]).max()), 1e-12)
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.25), layout="constrained")
    fig.suptitle(f"Restoring EHT-style black hole images · {LABELS[split]}", fontsize=16, fontweight="bold")
    for ax, title in zip(axes[0], ("EHT-style input", "U-Net recovery", "Clean simulation", "Residual")):
        ax.set_title(title, fontsize=11, fontweight="bold")
    for row, i in enumerate(examples):
        a, inc = targets[i]
        for col, pixels in enumerate((raw[i], restored[i], clean[i], restored[i] - clean[i])):
            ax = axes[row, col]
            ax.set(xticks=[], yticks=[], xlim=(11.5, 51.5), ylim=(11.5, 51.5))
            if col == 3:
                residual = ax.imshow(pixels, origin="lower", cmap="RdBu_r", vmin=-bound, vmax=bound)
            else:
                intensity = ax.imshow(pixels, origin="lower", cmap="inferno", norm=PowerNorm(.55, vmin=0, vmax=vmax))
        axes[row, 0].set_ylabel(f"ID {observations['ids'][i]}\na = {a:.3f}\ni = {inc:.1f}°", rotation=0,
                                labelpad=34, va="center", fontsize=9)
        before, after = (reconstruction_metrics(clean[i], pixels[i]) for pixels in (raw, restored))
        axes[row, 1].set_xlabel(f"PSNR {before['psnr_db']:.1f} → {after['psnr_db']:.1f} dB\n"
                                  f"SSIM {before['ssim']:.3f} → {after['ssim']:.3f}", fontsize=8)
    fig.colorbar(intensity, ax=axes[:, :3], orientation="horizontal", shrink=.68, aspect=37,
                 label="Intensity / median clean training peak")
    fig.colorbar(residual, ax=axes[:, 3], orientation="horizontal", aspect=16, label="Recovery − truth")
    save_figure(fig, out, "eht_reconstruction_examples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLIT_NAMES, default=SPLIT_NAMES)
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Split names must be distinct.")
    args.out.mkdir(parents=True, exist_ok=True)
    names = ("cnn_scores", "cnn_predictions", "paired_mae_changes", "image_quality", "physical_diagnostics")
    panels = {split: score_split(args.source / split) for split in args.splits}
    for i, name in enumerate(names):
        csv_write(args.out / f"{name}.csv", [row for result in panels.values() for row in result[i]])
    prediction_figure([row for result in panels.values() for row in result[2]], args.splits, args.out)
    example_split = "random" if "random" in panels else args.splits[0]
    example_figure(panels[example_split][-1], example_split, args.out)


if __name__ == "__main__":
    main()
