"""Score saved held-out arrays and export figures for the autoencoder benchmark."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from scipy.ndimage import gaussian_filter

from .alignment import expected_alignment, load_arrays, sha256
from .data import SPLIT_NAMES
from .report import TARGETS, csv_write, metrics


PREDICTORS = {
    "direct": "Degraded → CNN", "joint_1": "Joint U-Net · λ=1", "joint_01": "Joint U-Net · λ=0.1",
    "restored": "Restored → CNN", "fusion_random": "CNN + random latent", "fusion_ae": "CNN + AE latent",
}
RESTORERS = {
    "input": "Degraded input", "wiener": "Wiener", "restore": "Restoration-only U-Net",
    "joint_1": PREDICTORS["joint_1"], "joint_01": PREDICTORS["joint_01"],
}
COLORS = {"direct": "#24374b", "input": "#24374b", "joint_1": "#b34242", "joint_01": "#c57c23",
          "restored": "#819330", "fusion_random": "#7b8392", "fusion_ae": "#007d82",
          "wiener": "#7b8392", "restore": "#007d82"}
SPLIT_LABELS = {"random": "Random holdout", "spin_gap": "Spin gap", "inclination_gap": "Inclination gap"}


def structural_similarity(reference, estimate):
    """Gaussian-window SSIM with population moments and a fixed data range of 1."""
    def smooth(image):
        return gaussian_filter(image, sigma=1.5, radius=5, axes=(-2, -1))

    x, y = reference.astype(np.float64), estimate.astype(np.float64)
    mx, my = smooth(x), smooth(y)
    covariance = smooth(x * y) - mx * my
    variance = smooth(x * x) - mx**2 + smooth(y * y) - my**2
    score = ((2 * mx * my + .01**2) * (2 * covariance + .03**2) /
             ((mx**2 + my**2 + .01**2) * (variance + .03**2)))
    return score[..., 5:-5, 5:-5].mean(axis=(-2, -1))


def morphology(pixels):
    axis = np.arange(64) - 31.5
    radius = np.hypot(axis[:, None], axis[None, :])
    positive = np.maximum(pixels, 0)
    flux = positive.sum(axis=(-2, -1)).clip(min=1e-12)
    mean_radius = (positive * radius).sum(axis=(-2, -1)) / flux
    asymmetry = np.abs(positive - positive[..., ::-1, ::-1]).sum(axis=(-2, -1)) / (2 * flux)
    return mean_radius, asymmetry


def reconstruction_metrics(clean, estimate):
    mse = np.square(clean.astype(np.float64) - estimate).mean(axis=(-2, -1))
    clean_flux = clean.sum(axis=(-2, -1), dtype=np.float64)
    estimated_flux = estimate.sum(axis=(-2, -1), dtype=np.float64)
    ref_radius, ref_asymmetry = morphology(clean)
    radius, asymmetry = morphology(estimate)
    return {
        "psnr_db": -10 * np.log10(np.maximum(mse, 1e-20)),
        "ssim": structural_similarity(clean, estimate),
        "flux_relative_error": np.abs(estimated_flux - clean_flux) / np.maximum(np.abs(clean_flux), 1e-12),
        "radius_mae_px": np.abs(radius - ref_radius),
        "asymmetry_mae": np.abs(asymmetry - ref_asymmetry),
    }


def load_split(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not (path / "observations.sha256").is_file():
        legacy = Path(__file__).with_name("legacy_autoencoder_hashes.json")
        trusted = json.loads(legacy.read_text(encoding="ascii")).get(path.name, {})
        if any(sha256(path / name) != trusted.get(name) for name in ("split.csv", "config.json")):
            raise ValueError(f"Unrecognized legacy observation ordering metadata: {path}")
    data = load_arrays(path / "observations.npz", expected_alignment(path, config))
    with (path / "split.csv").open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    for partition in ("test", "validation"):
        rows = [r for r in manifest if r["partition"] == partition]
        targets = data["targets" if partition == "test" else "validation_targets"]
        np.testing.assert_array_equal(targets, [[float(r[k]) for k in ("spin", "inc_deg")] for r in rows])
        if partition == "test":
            np.testing.assert_array_equal(data["ids"], [int(r["id"]) for r in rows])
    return config, data


def physical_diagnostics(prediction=None, restoration=None, clean=None):
    """Summarize raw physical-range violations without altering the scored predictions."""
    result = {}
    if prediction is not None:
        spin, inclination = np.moveaxis(prediction, -1, 0)
        result.update(n_predictions=spin.size, spin_below_zero=int((spin < 0).sum()),
                      spin_above_one=int((spin > 1).sum()), max_spin=float(spin.max()), min_spin=float(spin.min()),
                      inclination_below_zero=int((inclination < 0).sum()),
                      inclination_above_90=int((inclination > 90).sum()),
                      max_inclination=float(inclination.max()), min_inclination=float(inclination.min()))
    if restoration is not None:
        negative_pixels = sum(np.count_nonzero(image < 0) for image in restoration)
        negative_flux = sum(np.maximum(-image, 0).sum(dtype=np.float64) for image in restoration)
        result.update(n_pixels=restoration.size, negative_pixels=negative_pixels,
                      negative_pixel_fraction=negative_pixels / restoration.size,
                      negative_flux_fraction=negative_flux / (len(restoration) * clean.sum(dtype=np.float64)))
    return result


def score_split(path, diagnostics=None):
    config, data = load_split(path)
    keys = expected_alignment(path, config)
    groups = {case: [pos for pos, spec in enumerate(config["test_specs"]) if spec[0] == case]
              for case, _ in config["test_specs"]}
    groups["controlled"] = [pos for case in config["controlled"] for pos in groups[case]]
    split, seeds = config["split"], config["seeds"]
    predictions, comparisons, images, summary = [], [], [], []
    targets, validation_targets = data["targets"], data["validation_targets"]
    n_test, n_obs = len(targets), len(config["test_specs"])
    boot = np.random.default_rng(2026).integers(n_test, size=(2000, n_test))
    errors = {}

    for method in PREDICTORS:
        errors[method] = {case: [] for case in groups}
        for seed in seeds:
            source = load_arrays(path / f"{method}_{seed}.npz", keys)
            preds, validation = source["predictions"], source["validation_predictions"]
            if (preds.shape != (n_obs, n_test, 2) or
                validation.shape != (len(config["validation_specs"]), len(validation_targets), 2) or
                not (np.isfinite(preds).all() and np.isfinite(validation).all())):
                raise ValueError(f"Invalid prediction arrays for {split} {method} seed {seed}")
            if diagnostics is not None and method.startswith("joint_"):
                positions = groups["controlled"]
                diagnostics.append(dict(split=split, method=method, seed=seed, condition="controlled",
                                        **physical_diagnostics(preds[positions], source["restoration"][positions], data["clean"])))
            val_mae = np.abs(validation - validation_targets).mean(axis=(0, 1))
            for case, positions in groups.items():
                subset = preds[positions]
                absolute = np.abs(subset - targets).mean(axis=0)
                errors[method][case].append(absolute)
                mae, r2 = metrics(np.tile(targets, (len(positions), 1)), subset.reshape(-1, 2))
                for axis, target in enumerate(TARGETS):
                    predictions.append(dict(split=split, method=method, seed=seed, condition=case, target=target,
                                            mae=mae[axis], r2=r2[axis], validation_mae=val_mae[axis],
                                            n_ids=n_test, n_observations=len(positions)))

    for method in PREDICTORS:
        if method == "direct":
            continue
        for comparator in ("direct", "fusion_random") if method == "fusion_ae" else ("direct",):
            for case in groups:
                delta = (np.asarray(errors[method][case]) - errors[comparator][case]).mean(axis=0)
                interval = np.percentile(delta[boot].mean(axis=1), [2.5, 97.5], axis=0)
                for axis, target in enumerate(TARGETS):
                    comparisons.append(dict(split=split, method=method, comparator=comparator,
                                            condition=case, target=target, delta_mae=delta[:, axis].mean(),
                                            lo95=interval[0, axis], hi95=interval[1, axis], n_ids=n_test))

    for method in RESTORERS:
        for seed in ([-1] if method in ("input", "wiener") else seeds):
            if method == "input":
                estimates = data["inputs"]
            elif method == "wiener":
                estimates = data["wiener"]
            else:
                stem = path / f"{method}_{seed}"
                estimates = load_arrays(stem.with_suffix(".npz"), keys)["restoration"]
                fitted = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
                summary.append(dict(split=split, method=method, seed=seed,
                                    validation_normalized_mse=fitted["history"][fitted["best_epoch"] - 1]["validation"][2]))
            expected = len(groups["controlled"]) if method == "wiener" else n_obs
            if estimates.shape != (expected, n_test, 64, 64) or not np.isfinite(estimates).all():
                raise ValueError(f"Invalid reconstruction arrays for {split} {method} seed {seed}")
            values = reconstruction_metrics(data["clean"][None], estimates)
            for case, positions in groups.items():
                if max(positions) < len(estimates):
                    images.append(dict(split=split, method=method, seed=seed, condition=case, n_ids=n_test,
                                       **{key: value[positions].mean() for key, value in values.items()}))
    return predictions, comparisons, images, summary


def save_figure(fig, directory, name):
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def prediction_figure(rows, splits, out):
    fig, axes = plt.subplots(len(splits), 2, figsize=(10.8, 2.42 * len(splits) + .6),
                             squeeze=False, layout="constrained")
    methods = tuple(PREDICTORS)
    fig.suptitle("Parameter prediction from degraded black hole images", fontsize=17, fontweight="bold")
    fig.supxlabel("Dots show mean MAE across model seeds. Lines show the seed range.", fontsize=9)
    for ax_row, split in zip(axes, splits):
        for ax, target, units in zip(ax_row, TARGETS, ("Spin MAE", "Inclination MAE (°)")):
            seed_values = [[r["mae"] for r in rows if r["method"] == method and r["condition"] == "controlled"
                            and r["split"] == split and r["target"] == target] for method in methods]
            positions = np.arange(len(methods))
            means = np.mean(seed_values, axis=1)
            upper = np.max(seed_values, axis=1)
            ax.hlines(positions, np.min(seed_values, axis=1), upper,
                      colors=[COLORS[m] for m in methods], linewidths=2.2)
            ax.scatter(means, positions, c=[COLORS[m] for m in methods], s=46, zorder=3)
            for pos, (value, endpoint) in enumerate(zip(means, upper)):
                ax.annotate(f"{value:.4f}" if target == "spin" else f"{value:.2f}", (endpoint, pos),
                            xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
            ax.set(yticks=positions, yticklabels=[PREDICTORS[m] for m in methods] if ax is ax_row[0] else [],
                   xlim=(min(np.min(seed_values) * .8, means.min() * .85), np.max(seed_values) * 1.19),
                   xlabel=units, title=SPLIT_LABELS[split])
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.25)
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
    save_figure(fig, out, "prediction_mae")


def restoration_figure(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.65), layout="constrained")
    fig.suptitle("Restoration quality at a 20 µas beam", fontsize=16, fontweight="bold")
    cases = ("20-noise0", "20-low", "20-mid", "20-high")
    for ax, metric, label in zip(axes, ("psnr_db", "ssim"), ("PSNR (dB)", "SSIM")):
        for method, name in RESTORERS.items():
            values = [np.mean([r[metric] for r in rows if r["method"] == method and r["condition"] == case])
                      for case in cases]
            ax.plot((0, 1, 3, 5), values, marker="o", color=COLORS[method], label=name)
        ax.set(xlabel="Noise SD (% of training reference peak)", ylabel=label, xticks=(0, 1, 3, 5))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.22)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    save_figure(fig, out, "restoration_metrics")


def reconstruction_figure(source, out, method, *, name="black_hole_reconstructions", examples=None,
                          show_negative=False, reference_method=None):
    config, data = load_split(source)
    obs = config["test_specs"].index(["20-mid", 3])
    saved = load_arrays(source / f"{method}_{config['seeds'][0]}.npz", expected_alignment(source, config))
    restored = saved["restoration"][obs]
    if examples is None:
        order = np.argsort(data["targets"][:, 1], kind="stable")
        examples = order[np.rint(np.array([.15, .50, .85]) * (len(order) - 1)).astype(int)]
    vmax = data["clean"][examples].max()
    bound = np.abs(restored[examples] - data["clean"][examples]).max()
    if reference_method and reference_method != method:
        reference = load_arrays(source / f"{reference_method}_{config['seeds'][0]}.npz",
                                expected_alignment(source, config))["restoration"][obs, examples]
        bound = max(bound, np.abs(reference - data["clean"][examples]).max())
    columns = 5 if show_negative else 4
    negative_bound = max(float(-restored[examples].min()), 1e-12)
    fig, axes = plt.subplots(len(examples), columns, figsize=(2.45 * columns, 7.5), layout="constrained")
    fig.suptitle(f"Black hole image restoration · {RESTORERS[method]}\n20 µas FWHM · noise SD 3% of reference peak",
                 fontsize=15, fontweight="bold")
    for ax, label in zip(axes[0], ("Degraded input", "Reconstruction", "Clean simulation", "Residual", "Negative intensity")):
        ax.set_title(label, fontsize=11, fontweight="bold")
    for row, index in enumerate(examples):
        spin, inclination = data["targets"][index]
        clean, result = data["clean"][index], restored[index]
        pixels = (data["inputs"][obs, index], result, clean, result - clean, np.maximum(-result, 0))
        for col, (ax, pixel) in enumerate(zip(axes[row], pixels)):
            ax.set(xticks=[], yticks=[], xlim=(11.5, 51.5), ylim=(11.5, 51.5))
            if col == 3:
                residual = ax.imshow(pixel, cmap="RdBu_r", origin="lower", vmin=-bound, vmax=bound)
            elif col == 4:
                negative = ax.imshow(pixel, cmap="Blues", origin="lower", vmin=0, vmax=negative_bound)
            else:
                intensity = ax.imshow(pixel, cmap="inferno", origin="lower", norm=PowerNorm(.55, vmin=0, vmax=vmax))
        axes[row, 0].set_ylabel(f"ID {data['ids'][index]}\na = {spin:.3f}\ni = {inclination:.1f}°", rotation=0,
                                labelpad=34, va="center", fontsize=9)
        before, after = (reconstruction_metrics(clean, pixel) for pixel in (pixels[0], result))
        axes[row, 1].set_xlabel(f"PSNR {before['psnr_db']:.1f} → {after['psnr_db']:.1f} dB\n"
                                  f"SSIM {before['ssim']:.2f} → {after['ssim']:.2f}", fontsize=8)
    fig.colorbar(intensity, ax=axes[:, :3], orientation="horizontal", shrink=.68, aspect=38,
                 label="Intensity / median clean training peak")
    fig.colorbar(residual, ax=axes[:, 3], orientation="horizontal", aspect=16, label="Reconstruction − truth")
    if show_negative:
        fig.colorbar(negative, ax=axes[:, 4], orientation="horizontal", aspect=16, label="Negative magnitude")
    save_figure(fig, out, name)
    return data["ids"][examples].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", choices=SPLIT_NAMES, nargs="+", default=SPLIT_NAMES)
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Split names must be distinct.")
    args.out.mkdir(parents=True, exist_ok=True)
    diagnostics = []
    predictions, comparisons, images, validation = [
        [row for split_values in values for row in split_values]
        for values in zip(*(score_split(args.source / split, diagnostics) for split in args.splits))
    ]
    csv_write(args.out / "prediction_metrics.csv", predictions)
    csv_write(args.out / "paired_prediction_deltas.csv", comparisons)
    csv_write(args.out / "restoration_metrics.csv", images)
    csv_write(args.out / "restoration_validation.csv", validation)
    csv_write(args.out / "physical_diagnostics.csv", diagnostics)
    ranking = {}
    aggregate = []
    for target in TARGETS:
        rows = []
        for method in PREDICTORS:
            matched = [r for r in predictions if r["condition"] == "controlled" and r["method"] == method
                       and r["target"] == target]
            rows.append(dict(target=target, method=method,
                             mean_validation_mae=np.mean([r["validation_mae"] for r in matched]),
                             mean_test_mae=np.mean([r["mae"] for r in matched]),
                             mean_test_r2=np.mean([r["r2"] for r in matched])))
        rows.sort(key=lambda row: row["mean_validation_mae"])
        ranking[target] = [row["method"] for row in rows]
        aggregate.extend(dict(validation_rank=rank, **row) for rank, row in enumerate(rows, start=1))
    csv_write(args.out / "controlled_summary.csv", aggregate)
    restorer = min((m for m in RESTORERS if m not in ("input", "wiener")), key=lambda method: np.mean([
        r["validation_normalized_mse"] for r in validation if r["method"] == method
    ]))
    prediction_figure(predictions, args.splits, args.out)
    restoration_figure(images, args.out)
    figure_split = "random" if "random" in args.splits else args.splits[0]
    examples = reconstruction_figure(args.source / figure_split, args.out, restorer, reference_method="joint_1")
    reconstruction_figure(args.source / figure_split, args.out, "joint_1", name="joint_reconstructions",
                          show_negative=True, reference_method=restorer)
    selection = json.dumps(dict(predictor_validation_ranking=ranking, restoration_validation_winner=restorer,
                                figure_split=figure_split, figure_simulation_ids=examples), indent=2)
    (args.out / "selection.json").write_text(selection + "\n", encoding="utf-8")
    print(selection)


if __name__ == "__main__":
    main()
