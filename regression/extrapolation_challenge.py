"""Compare model and search choices on the original and shifted rectangles."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .alignment import alignment, expected_alignment, load_arrays, save_arrays, sha256
from .autoencoder import evaluate, fit, make_model
from .autoencoder_run import CONTROLLED, TEST_DRAWS, VALIDATION, controlled_images, observation
from .autoencoder_studies import central_split, exterior_groups
from .catalog import candidate_grid
from .data import load_dataset, write_split
from .extrapolation_models import (feature_inverse, fit_features, neural_forward, polynomial_models, rbf_models,
                                   search, select_forward, tangent_extension)
from .model import _deterministic_algorithms
from .run import ROOT, json_write


OFFSETS = {"central": (0, 0), "shifted": (-2, 2)}
SEEDS = (0, 1, 2)
DETERMINISTIC = ("thin_plate", "quadratic")
NEURAL = ("cnn_60", "cnn_300", "joint_60", "feature_mlp", "forward_mlp", "forward_tangent")


def run_rectangle(dataset, name, out, original, device):
    out.mkdir(parents=True, exist_ok=False)
    offset = np.asarray(OFFSETS[name])
    split = central_split(SimpleNamespace(grid=dataset.grid - offset))
    train, validation, test = (split[role] for role in ("train", "validation", "test"))
    write_split(out / "split.csv", dataset, split)
    bounds = np.stack((dataset.targets[train].min(axis=0), dataset.targets[train].max(axis=0)))
    low, high = bounds
    span = high - low

    def normalize(labels):
        return (labels - low) / span

    train_specs = [(case, draw) for draw in range(2) for case in CONTROLLED]
    val_specs = [(case, 2) for case in VALIDATION]
    test_specs = [(case, draw) for case, (_, noise) in CONTROLLED.items()
                  for draw in (range(3, 3 + TEST_DRAWS) if noise else (3,))]
    keys = alignment(dataset.ids[test], dataset.ids[validation], test_specs, val_specs)
    scale = float(np.median(dataset.images["clean"][train].max(axis=(1, 2))))
    blurred, noise_peak = controlled_images(dataset, train)

    def images(specs, rows):
        return np.stack([observation(dataset, blurred, noise_peak, case, draw, rows) for case, draw in specs]) / scale

    train_images, val_images, test_images = (images(specs, rows) for specs, rows in
                                             ((train_specs, train), (val_specs, validation), (test_specs, test)))
    train_y, val_y, test_y = (dataset.targets[rows] for rows in (train, validation, test))
    groups = exterior_groups(dataset.grid[test] - offset)
    config = dict(rectangle=name, grid_min=(6 + offset).tolist(), grid_max=(18 + offset).tolist(),
                  physical_bounds=bounds.tolist(), test_specs=test_specs, validation_specs=val_specs,
                  train_specs=train_specs, scale=scale, noise_peak=noise_peak, seeds=SEEDS, device=str(device),
                  archive_sha256=dataset.archive_sha256, dataset_sha256=dataset.dataset_sha256,
                  torch=str(torch.__version__), source_sha256={file: sha256(Path(__file__).with_name(file)) for file in
                  ("extrapolation_challenge.py", "extrapolation_models.py", "autoencoder_studies.py", "autoencoder.py",
                   "alignment.py", "catalog.py", "autoencoder_run.py", "data.py", "model.py")})
    json_write(out / "config.json", config)
    save_arrays(out / "targets.npz", keys, test_targets=test_y, validation_targets=val_y,
                grid=dataset.grid[test], groups=groups)

    def record(method, seed, pred, validation_pred, **metadata):
        stem = out / (method if seed is None else f"{method}_{seed}")
        shape = (len(test_specs), len(test), 2)
        val_shape = (len(val_specs), len(validation), 2)
        if pred.size != np.prod(shape) or validation_pred.size != np.prod(val_shape):
            raise ValueError(f"Unexpected prediction dimensions for {stem}")
        save_arrays(stem.with_suffix(".npz"), keys, predictions=np.asarray(pred).reshape(shape),
                    validation_predictions=np.asarray(validation_pred).reshape(val_shape))
        json_write(stem.with_suffix(".json"), dict(method=method, seed=seed, **metadata))

    if name == "central":
        old = json.loads((original / "config.json").read_text())
        old_keys = expected_alignment(original, old)
        if (original / "split.csv").read_bytes() != (out / "split.csv").read_bytes():
            raise ValueError("Central membership differs from original")
        old_images = load_arrays(original / "observations.npz", old_keys)["inputs"]
        np.testing.assert_array_equal(old_images, test_images)

    # The forward comparisons differ only in how they predict the same feature templates.
    template, encode, feature_center, basis = fit_features([values[train] / scale for values in blurred.values()])
    np.savez_compressed(out / "pca.npz", center=feature_center, basis=basis)
    val_features, test_features = encode(val_images), encode(test_images)
    norm_train = normalize(train_y)
    flat_val = np.tile(val_y, (len(val_specs), 1))
    bounded, extended = candidate_grid(low, high)

    def compare_forward(name, seed, candidates, *, tangent=False):
        model, option, scores = select_forward(candidates, bounded, val_features, flat_val, normalize)
        val_pred = search(bounded, model(bounded), val_features) * span + low
        pred = search(extended, model(extended), test_features) * span + low
        details = dict(selected=option, validation_search_scores=scores, bounded_candidates=len(bounded),
                       extended_candidates=len(extended))
        record(name, seed, pred, val_pred, **details)
        if tangent:
            pred = search(extended, tangent_extension(model, extended), test_features) * span + low
            record("forward_tangent", seed, pred, val_pred, **details)

    for method, candidates in (("thin_plate", rbf_models), ("quadratic", polynomial_models)):
        print(f"{name}: {method}", flush=True)
        compare_forward(method, None, candidates(norm_train, template))
    if name == "central":
        original_catalog = load_arrays(original / "catalog_extended.npz", old_keys)["predictions"]
        replay = load_arrays(out / "thin_plate.npz", keys)["predictions"]
        np.testing.assert_array_equal(replay, original_catalog)
        print("Central catalog predictions match the original study bit-for-bit", flush=True)

    x_train, x_val, x_test = (torch.as_tensor(panel[:, :, None], device=device)
                               for panel in (train_images, val_images, test_images))
    clean = torch.as_tensor(dataset.images["clean"][:, None] / scale, device=device)
    train_ids, val_ids = (torch.as_tensor(rows, device=device) for rows in (train, validation))
    train_features = encode(train_images)
    flat_train = np.tile(train_y, (len(train_specs), 1))
    for seed in SEEDS:
        print(f"{name} seed {seed}: feature MLP and neural forward search", flush=True)
        with _deterministic_algorithms(device):
            inverse, best, loss, state = feature_inverse(train_features, normalize(flat_train), val_features,
                                                        normalize(flat_val), seed, device)
            record("feature_mlp", seed, inverse(test_features) * span + low, inverse(val_features) * span + low,
                   selected_epoch=best, normalization_weighted_validation_mae=loss)
            torch.save({**state, "state": {k: v.cpu() for k, v in state["state"].items()}},
                       out / f"feature_mlp_{seed}.pt")
            compare_forward("forward_mlp", seed, neural_forward(norm_train, template, seed, device), tangent=True)

        for method, architecture, epochs, patience, weight in (
            ("cnn_60", "direct", 60, 15, 0.), ("cnn_300", "direct", 300, 300, 0.),
            ("joint_60", "joint_01", 60, 15, .1),
        ):
            print(f"{name} seed {seed}: {method}", flush=True)
            if name == "central" and method != "cnn_300":
                stem = original / f"{architecture}_{seed}"
                prior = load_arrays(stem.with_suffix(".npz"), old_keys)
                details = json.loads(stem.with_suffix(".json").read_text())
                record(method, seed, prior["predictions"], prior["validation_predictions"],
                       selected_epoch=details["best_epoch"], reuse=str(stem.with_suffix(".npz").resolve()))
                continue
            model = make_model(architecture, seed, device)
            fitted = fit(model, (x_train, train_ids, None), (x_val, val_ids, None), dataset.targets, clean, seed=seed,
                         epochs=epochs, patience=patience, reconstruction_weight=weight)
            pred = evaluate(model, x_test)[0].cpu().numpy() * fitted.std + fitted.mean
            val_pred = evaluate(model, x_val)[0].cpu().numpy() * fitted.std + fitted.mean
            torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "mean": fitted.mean.tolist(),
                        "std": fitted.std.tolist()}, out / f"{method}_{seed}.pt")
            record(method, seed, pred, val_pred, selected_epoch=fitted.best_epoch, history=fitted.history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset.zip")
    parser.add_argument("--original", type=Path, default=ROOT / "data" / "autoencoder-followup" / "extrapolation")
    parser.add_argument("--rectangle", choices=OFFSETS, nargs="+", default=list(OFFSETS))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if len(set(args.rectangle)) != len(args.rectangle) or any((args.out / x).exists() for x in args.rectangle):
        parser.error("Use distinct rectangles and a fresh output directory for each.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    dataset = load_dataset(args.data)
    for name in args.rectangle:
        run_rectangle(dataset, name, args.out / name, args.original, device)


if __name__ == "__main__":
    main()
