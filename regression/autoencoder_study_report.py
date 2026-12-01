"""Score the frozen autoencoder follow-ups and draw their paired comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np

from .alignment import expected_alignment, load_arrays
from .autoencoder_report import (load_split, physical_diagnostics, plt, reconstruction_figure,
                                 save_figure, structural_similarity)
from .autoencoder_studies import exterior_groups
from .report import csv_write
from .run import json_write


NAMES = {
    "catalog_bounded": "Bounded catalog", "catalog_extended": "Extrapolating catalog",
    "direct": "Direct CNN", "joint_1": "Joint · λ=1", "joint_01": "Joint · λ=0.1",
}
COLORS = dict(zip(NAMES, ("#7d8796", "#007d82", "#24374b", "#b34242", "#c57c23")))
HEAD_METRICS = ("inclination_mae_deg", "spin_mae", "psnr_db", "ssim")


def per_observation_images(clean, reconstructed):
    def score(image):
        mse = np.square(clean.astype(np.float64) - image).mean(axis=(-2, -1))
        return np.stack((-10 * np.log10(np.maximum(mse, 1e-20)), structural_similarity(clean, image)), axis=-1)

    return np.stack([score(image) for image in reconstructed])


def stored_outputs(path, method, seed, keys, shape):
    stem = method if seed is None else f"{method}_{seed}"
    saved = load_arrays(path / f"{stem}.npz", keys)
    pred, rec = saved["predictions"], saved.get("restoration")
    if pred.shape != (*shape, 2) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid predictions for {stem}")
    if rec is not None and (rec.shape != (*shape, 64, 64) or not np.isfinite(rec).all()):
        raise ValueError(f"Invalid restoration for {stem}")
    return pred, rec


def bootstrap(values):
    """Resample paired IDs and also show sensitivity to resampling the five seed pairs."""
    rng = np.random.default_rng(20261126)
    seeds, n_ids = values.shape[:2]
    i = rng.integers(n_ids, size=(4000, n_ids))
    s = rng.integers(seeds, size=(4000, seeds))
    by_id = values.mean(axis=0)[i].mean(axis=1)
    crossed = values[s[:, :, None], i[:, None, :]].mean(axis=(1, 2))
    return np.percentile(by_id, [2.5, 97.5], axis=0), np.percentile(crossed, [2.5, 97.5], axis=0)


def head_study(source, out, config, obs, keys):
    diagnostics, levels, seed_rows, deltas = [], [], [], []
    for seed in config["seeds"]:
        sides = []
        for method in ("joint_01", "joint_01_separate"):
            pred, rec = stored_outputs(source, method, seed, keys, obs["inputs"].shape[:2])
            errors = np.abs(pred - obs["targets"])[..., ::-1]
            scores = np.concatenate((errors, per_observation_images(obs["clean"], rec)), axis=-1).mean(axis=0)
            sides.append(scores)
            diagnostics.append(dict(method=method, seed=seed, **physical_diagnostics(pred, rec, obs["clean"])))
        delta = sides[1] - sides[0]
        deltas.append(delta)
        seed_rows.extend(dict(seed=seed, metric=metric, shared=a, separate=b, delta=d)
                         for metric, a, b, d in zip(HEAD_METRICS, *(s.mean(axis=0) for s in sides), delta.mean(axis=0)))
    values = np.asarray(deltas)
    for group in ("all", *np.unique(obs["grid"][:, 1])):
        mask = np.ones(len(obs["ids"]), dtype=bool) if group == "all" else obs["grid"][:, 1] == group
        group_values = values[:, mask]
        id_only, both = bootstrap(group_values)
        for n, (metric, margin) in enumerate(zip(HEAD_METRICS, config["head_margins"])):
            levels.append(dict(inclination_grid_level=group,
                               inclination_deg="" if group == "all" else obs["targets"][mask][0, 1],
                               metric=metric, n_ids=int(mask.sum()), margin=margin, delta=group_values[:, :, n].mean(),
                               id_lo95=id_only[0, n], id_hi95=id_only[1, n],
                               paired_seed_id_lo95=both[0, n], paired_seed_id_hi95=both[1, n]))
    csv_write(out / "head_seed_metrics.csv", seed_rows)
    csv_write(out / "head_paired_deltas.csv", levels)
    csv_write(out / "head_physical_diagnostics.csv", diagnostics)
    primary, spin, psnr, ssim = levels[:4]
    point_guardrails = spin["delta"] <= spin["margin"] and all(r["delta"] >= r["margin"] for r in (psnr, ssim))
    guarded_intervals = (spin["paired_seed_id_hi95"] <= spin["margin"] and
                         all(r["paired_seed_id_lo95"] >= r["margin"] for r in (psnr, ssim)))
    decision = "not_supported"
    lo, hi, middle, margin = (primary[k] for k in ("paired_seed_id_lo95", "paired_seed_id_hi95", "delta", "margin"))
    if hi <= margin and guarded_intervals:
        decision = "meaningful_gain_on_revisited_band"
    elif middle <= margin and hi < 0 and point_guardrails:
        decision = "promising_on_revisited_band"
    elif lo <= margin and hi >= 0:
        decision = "inconclusive"
    json_write(out / "head_decision.json", dict(decision=decision, mean_guardrails=bool(point_guardrails),
               interval_guardrails=bool(guarded_intervals), band_previously_examined=True))

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.7), layout="constrained")
    labels = ("Inclination MAE (°)", "Spin MAE", "PSNR (dB)", "SSIM")
    for metric, label, ax, row in zip(HEAD_METRICS, labels, axes.flat, levels):
        seed_values = [r["delta"] for r in seed_rows if r["metric"] == metric]
        ax.axvline(0, color="#53616e", linewidth=1)
        ax.axvline(row["margin"], color="#b34242", linestyle="--", linewidth=1.1)
        ax.scatter(seed_values, np.arange(1, len(seed_values) + 1), color="#007d82", zorder=3)
        ax.hlines(0, row["paired_seed_id_lo95"], row["paired_seed_id_hi95"], color="#24374b", linewidth=2)
        ax.scatter(row["delta"], 0, color="#24374b", marker="D", zorder=3)
        ax.set(title=label, yticks=range(len(seed_values) + 1),
               yticklabels=["Mean", *[f"Seed {s}" for s in config["seeds"]]])
        ax.grid(axis="x", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Separate minus shared U-Net readouts", fontsize=16, fontweight="bold")
    fig.supxlabel("Bars show paired seed-and-ID intervals. Dashed lines mark practical margins.", fontsize=9)
    save_figure(fig, out, "head_differences")


def extrapolation_study(source, out, config, obs, keys):
    groups = exterior_groups(obs["grid"])
    low, high = np.asarray(config["train_min"]), np.asarray(config["train_max"])
    truth = obs["targets"]
    outside = (truth < low) | (truth > high)
    direction = np.where(truth < low, 1, -1)
    boundary_error = np.abs(truth - truth.clip(low, high))
    group_rows, level_rows, paired_rows, condition_rows, diagnostics, averages = [], [], [], [], [], {}
    ids_by_group = {g: groups == g for g in np.unique(groups)}
    for spin_side, spin_limit in (("low", truth[:, 0] < low[0]), ("high", truth[:, 0] > high[0])):
        for inc_side, inc_limit in (("low", truth[:, 1] < low[1]), ("high", truth[:, 1] > high[1])):
            ids_by_group[f"far_both_{spin_side}_{inc_side}"] = ids_by_group["far_both"] & spin_limit & inc_limit
    ids_by_group["all"] = np.ones(len(groups), dtype=bool)
    mean_errors = {}
    crosses = np.where(truth < low, low, high)
    spec_cases = np.asarray([case for case, _ in config["test_specs"]])

    for method in NAMES:
        seeds = [None] if method.startswith("catalog_") else config["seeds"]
        predictions, errors = [], []
        for seed in seeds:
            pred, rec = stored_outputs(source, method, seed, keys, obs["inputs"].shape[:2])
            p = pred.mean(axis=0)
            obs_errors = np.abs(pred - truth)
            absolute = obs_errors.mean(axis=0)
            predictions.append(p)
            errors.append(absolute)
            iq_draws = per_observation_images(obs["clean"], rec) if rec is not None else None
            iq = iq_draws.mean(axis=0) if iq_draws is not None else None
            cross = (direction * (pred - crosses)) < 0
            diagnostics.append(dict(method=method, seed=seed, **{
                **dict(n_pixels="", negative_pixels="", negative_pixel_fraction="", negative_flux_fraction=""),
                **physical_diagnostics(pred, rec, obs["clean"])},
                spin_outside_training=int(((pred[..., 0] < low[0]) | (pred[..., 0] > high[0])).sum()),
                inclination_outside_training=int(((pred[..., 1] < low[1]) | (pred[..., 1] > high[1])).sum())))
            for group, mask in ids_by_group.items():
                def inward(axis):
                    rows = mask & outside[:, axis]
                    return float((direction[rows, axis] * (p[rows, axis] - truth[rows, axis])).mean()) if rows.any() else ""

                def crossed(axis):
                    rows = mask & outside[:, axis]
                    return float(cross[:, rows, axis].mean()) if rows.any() else ""

                shuffled = (np.abs(pred[:, mask, None] - truth[mask][None, None]).mean(axis=(0, 1, 2))
                            if group.startswith("far_both_") else ("", ""))
                group_rows.append(dict(method=method, seed=seed, group=group, n_ids=int(mask.sum()),
                                       spin_mae=absolute[mask, 0].mean(), inclination_mae_deg=absolute[mask, 1].mean(),
                                       spin_bias=(p[mask, 0] - truth[mask, 0]).mean(),
                                       inclination_bias_deg=(p[mask, 1] - truth[mask, 1]).mean(),
                                       spin_inward_bias=inward(0), inclination_inward_bias_deg=inward(1),
                                       spin_crossed_face_fraction=crossed(0), inclination_crossed_face_fraction=crossed(1),
                                       shuffled_spin_mae=shuffled[0], shuffled_inclination_mae_deg=shuffled[1],
                                       psnr_db="" if iq is None else iq[mask, 0].mean(),
                                       ssim="" if iq is None else iq[mask, 1].mean()))
                if group in ("in_range", "far_spin", "far_inclination", "far_both"):
                    for case in config["controlled"]:
                        condition = spec_cases == case
                        error = obs_errors[condition][:, mask].mean(axis=(0, 1))
                        quality = iq_draws[condition][:, mask].mean(axis=(0, 1)) if iq_draws is not None else ("", "")
                        condition_rows.append(dict(method=method, seed=seed, group=group, condition=case,
                                                   spin_mae=error[0], inclination_mae_deg=error[1],
                                                   psnr_db=quality[0], ssim=quality[1]))
        averages[method] = np.mean(predictions, axis=0)
        mean_errors[method] = np.mean(errors, axis=0)

    for group, mask in ids_by_group.items():
        for axis, target in enumerate(("spin", "inclination_deg")):
            ext = mask & outside[:, axis]
            if not ext.any():
                continue
            for method, err in mean_errors.items():
                rng = np.random.default_rng(20261126)
                delta = err[ext, axis] - boundary_error[ext, axis]
                draw = rng.integers(len(delta), size=(2000, len(delta)))
                lo, hi = np.percentile(delta[draw].mean(axis=1), [2.5, 97.5])
                paired_rows.append(dict(group=group, target=target, method=method, n_ids=len(delta),
                                        boundary_mae=boundary_error[ext, axis].mean(), model_mae=err[ext, axis].mean(),
                                        delta=delta.mean(), id_lo95=lo, id_hi95=hi))

    for axis, target in enumerate(("spin", "inclination_deg")):
        for side, mask in (("low", truth[:, axis] < low[axis]), ("high", truth[:, axis] > high[axis])):
            for level in np.unique(obs["grid"][mask, axis]):
                rows = mask & (obs["grid"][:, axis] == level)
                for method, err in {**mean_errors, "boundary_oracle": boundary_error}.items():
                    level_rows.append(dict(method=method, target=target, side=side, grid_level=level,
                                           physical_value=truth[rows, axis][0], n_ids=int(rows.sum()),
                                           distance=boundary_error[rows, axis][0], mae=err[rows, axis].mean(),
                                           inward_bias="" if method == "boundary_oracle" else
                                           (direction[rows, axis] * (averages[method][rows, axis] - truth[rows, axis])).mean()))
    csv_write(out / "extrapolation_metrics.csv", group_rows)
    csv_write(out / "extrapolation_boundary_comparison.csv", paired_rows)
    csv_write(out / "extrapolation_by_level.csv", level_rows)
    csv_write(out / "extrapolation_by_condition.csv", condition_rows)
    csv_write(out / "extrapolation_physical_diagnostics.csv", diagnostics)
    extrapolation_figures(out, truth, low, high, averages, level_rows, groups)

    # Show one estimation example from in range and two opposite far corners.
    masks = (groups == "in_range", (groups == "far_both") & (truth < low).all(axis=1),
             (groups == "far_both") & (truth > high).all(axis=1))
    examples = [rows[len(rows) // 2] for rows in (np.flatnonzero(mask) for mask in masks)]
    reconstruction_figure(source, out, "joint_1", name="extrapolation_joint_montage", examples=examples,
                          show_negative=True)


def extrapolation_figures(out, truth, low, high, average, levels, groups):
    fig, axes = plt.subplots(2, len(NAMES), figsize=(15, 6.4), sharey="row", sharex="row", layout="constrained")
    fig.suptitle("Parameter recovery inside and outside the central training block", fontsize=16, fontweight="bold")
    for col, method in enumerate(NAMES):
        for axis, label in enumerate(("Spin", "Inclination (°)")):
            ax = axes[axis, col]
            span = (0, 1) if axis == 0 else (0, 90)
            ax.axvspan(low[axis], high[axis], color="#dbe3ea", alpha=.52)
            ax.axhline(low[axis], color="#808990", linestyle=":")
            ax.axhline(high[axis], color="#808990", linestyle=":")
            ax.plot(span, span, color="#343944", linewidth=.8)
            for group, color, size in (("other", "#607889", 9), ("far_both", "#b34242", 14)):
                selected = (groups == "far_both") == (group == "far_both")
                ax.scatter(truth[selected, axis], average[method][selected, axis], s=size, c=color, alpha=.55)
            if axis == 0:
                ax.set_title(NAMES[method])
            if col == 0:
                ax.set_ylabel(f"Predicted {label.lower()}")
            ax.set_xlabel(f"True {label.lower()}")
    fig.supxlabel("Points average controlled observations and model seeds. Red marks the far-on-both-axes group.", fontsize=9)
    save_figure(fig, out, "extrapolation_predicted_vs_true")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), layout="constrained")
    fig.suptitle("Error versus distance from training range", fontsize=16, fontweight="bold")
    for axis, (target, unit) in enumerate((("spin", "spin units"), ("inclination_deg", "degrees"))):
        for idx, side in enumerate(("low", "high")):
            ax = axes[axis, idx]
            for method, name in {**NAMES, "boundary_oracle": "Boundary oracle"}.items():
                rows = sorted((row for row in levels if (row["method"], row["target"], row["side"]) ==
                               (method, target, side)), key=lambda row: row["distance"])
                ax.plot([r["distance"] for r in rows], [r["mae"] for r in rows], marker="o", markersize=3,
                        label=name, color=COLORS.get(method, "#111111"), linestyle="--" if method == "boundary_oracle" else "-")
            ax.set(title=f"{side.title()} {'spin' if axis == 0 else 'inclination'}", xlabel=f"Distance ({unit})", ylabel=f"MAE ({unit})")
            ax.grid(alpha=.22)
    handles, labels = axes[-1, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    save_figure(fig, out, "extrapolation_distance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", nargs="+", choices=("heads", "extrapolation"), default=("heads", "extrapolation"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for study in args.study:
        source = args.source / study
        config, obs = load_split(source)
        keys = expected_alignment(source, config)
        np.testing.assert_array_equal(obs["grid"], np.column_stack(np.divmod(obs["ids"], 25)))
        run = head_study if study == "heads" else extrapolation_study
        run(source, args.out, config, obs, keys)
        print(f"Scored {study}", flush=True)


if __name__ == "__main__":
    main()
