"""Measure extrapolation on archived EHT-style images outside two training rectangles."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .autoencoder_studies import CENTRAL, central_split, exterior_groups
from .catalog import candidate_grid
from .data import load_dataset, write_split
from .extrapolation_challenge import OFFSETS
from .extrapolation_models import fit_features, neural_forward, rbf_models, tangent_extension
from .interpolation_search import SEEDS, STEPS, WIDTHS, indexed_search, latency, select_index
from .model import FittedRegressor, _deterministic_algorithms, fit
from .report import TARGETS, csv_write
from .run import ROOT, json_write


PHYSICAL_MAX = np.array([1., 90.])
CNN_EPOCHS = 450
CNN_PATIENCE = 145


def region_masks(groups):
    return {"outside_any": groups != "in_range", **{str(region): groups == region for region in np.unique(groups)}}


def report(out, truth, ids, grid, low, high, groups, predictions):
    masks = region_masks(groups)
    errors = {}
    individual, scores, pairs = [], [], []
    outside = np.where(truth < low, -1, np.where(truth > high, 1, 0))
    for (method, seed), values in predictions.items():
        error = abs(values - truth)
        errors[method, seed] = error
        crossed = np.where(outside < 0, values < low, values > high)
        for name, mask in masks.items():
            for axis, target in enumerate(TARGETS):
                affected = mask & (outside[:, axis] != 0)
                scores.append(dict(method=method, seed=seed, region=name, target=target, n=int(mask.sum()),
                                   mae=error[mask, axis].mean(), bias=(values - truth)[mask, axis].mean(),
                                   correct_face_rate=crossed[affected, axis].mean() if affected.any() else ""))
        for sid, ij, label, pred, residual, group in zip(ids, grid, truth, values, error, groups, strict=True):
            individual.append(dict(method=method, seed=seed, simulation_id=sid, j_a=ij[0], j_inc=ij[1], region=group,
                                   spin=label[0], inclination_deg=label[1], spin_pred=pred[0],
                                   inclination_pred_deg=pred[1], spin_abs_error=residual[0],
                                   inclination_abs_error_deg=residual[1]))

    methods = {method: np.stack([error for key, error in errors.items() if key[0] == method])
               for method, _ in predictions}
    comparisons = [("thin_plate", "cnn"), ("neural_forward", "cnn"), ("neural_tangent", "cnn"),
                   ("neural_forward", "thin_plate"), ("neural_tangent", "thin_plate"),
                   ("neural_tangent", "neural_forward"), ("thin_plate", "thin_plate_bounded"),
                   ("neural_forward", "neural_forward_bounded")]
    for name, mask in masks.items():
        count = int(mask.sum())
        draws = np.random.default_rng(2026).integers(count, size=(5000, count))
        for method, reference in comparisons:
            delta = (methods[reference] - methods[method])[:, mask, :]
            per_id = delta.mean(axis=0)
            interval = np.percentile(per_id[draws].mean(axis=1), [2.5, 97.5], axis=0)
            for axis, target in enumerate(TARGETS):
                by_seed = delta[:, :, axis].mean(axis=1)
                pairs.append(dict(method=method, reference=reference, region=name, target=target, n=count,
                                  gain=per_id[:, axis].mean(), lo95=interval[0, axis], hi95=interval[1, axis],
                                  seed_min=by_seed.min(), seed_max=by_seed.max()))
    csv_write(out / "predictions.csv", individual)
    csv_write(out / "scores.csv", scores)
    csv_write(out / "paired_gains.csv", pairs)


def run_rectangle(dataset, name, out, device):
    out.mkdir(parents=True, exist_ok=False)
    offset = np.asarray(OFFSETS[name])
    split = central_split(SimpleNamespace(grid=dataset.grid - offset))
    train, val, test = (split[key] for key in ("train", "validation", "test"))
    write_split(out / "split.csv", dataset, split)
    groups = exterior_groups(dataset.grid[test] - offset)
    raw = dataset.images["eht"]
    scale = float(np.median(dataset.images["clean"][train].max(axis=(1, 2))))
    targets = dataset.targets
    low, high = targets[train].min(axis=0), targets[train].max(axis=0)
    span = high - low
    coordinates = (targets - low) / span
    bounded, extended = candidate_grid(low, high)
    templates, encode, center, basis = fit_features([raw[train] / scale])
    feature_std = templates[0].std(axis=0)
    val_features = encode(raw[val] / scale)
    json_write(out / "config.json", dict(rectangle=name, grid_bounds=[(CENTRAL[0] + offset).tolist(),
                                                                       (CENTRAL[1] + offset).tolist()],
                                          training_bounds=[low.tolist(), high.tolist()], scale=scale,
                                          dataset_sha256=dataset.dataset_sha256, archive_sha256=dataset.archive_sha256,
                                          counts={key: len(index) for key, index in split.items()}, seeds=SEEDS,
                                          device=str(device), cnn_epochs=CNN_EPOCHS, cnn_patience=CNN_PATIENCE,
                                          bounded_candidates=len(bounded), extended_candidates=len(extended),
                                          search_domain=[[0, 1], [0, 90]]))

    predictors, selection, setup = {}, [], []
    for method, seed in [("thin_plate", None), *(("neural_forward", seed) for seed in SEEDS)]:
        print(f"{name}: selecting {method}, seed {seed}", flush=True)
        started = perf_counter()
        if seed is None:
            candidates = ((dict(smoothing=option), model) for option, model in rbf_models(coordinates[train], templates))
        else:
            candidates = ((dict(width=width, steps=steps), model) for width in WIDTHS for steps, model in
                          neural_forward(coordinates[train], templates, seed, device, width=width, checkpoints=STEPS))
        with _deterministic_algorithms(device):
            best, rows = select_index(candidates, bounded, val_features, coordinates[val], feature_std)
        _, bounded_features, weights, chosen, model = best
        selection_seconds = perf_counter() - started
        selection.extend(dict(method=method, seed=seed, width=row.get("width"), steps=row.get("steps"),
                              smoothing=row.get("smoothing"), weighting_power=row["weighting_power"],
                              validation_score=row["validation_score"], selected=row is chosen) for row in rows)
        catalogs = [(method, extended, model(extended)[:, 0, :]), (method + "_bounded", bounded, bounded_features)]
        if seed is not None:
            catalogs.append(("neural_tangent", extended, tangent_extension(model, extended)[:, 0, :]))
        for variant, grid, values in catalogs:
            start = perf_counter()
            index = indexed_search(grid, values, weights)
            index_ms = (perf_counter() - start) * 1000
            setup.append(dict(method=variant, seed=seed, candidates=len(grid), index_build_ms=index_ms,
                              model_and_validation_seconds=selection_seconds))

            def predict(images, *, index=index):
                return (index(encode(images / scale)) * span + low).clip(0, PHYSICAL_MAX)

            predictors[variant, seed] = predict
            if not variant.endswith("_bounded"):
                stem = variant if seed is None else f"{variant}_{seed}"
                np.savez_compressed(out / f"{stem}_catalog.npz", grid=grid, templates=values, weights=weights,
                                    feature_center=center, feature_basis=basis, scale=scale, low=low, span=span)
    csv_write(out / "validation_candidates.csv", selection)
    csv_write(out / "setup_time.csv", setup)

    for seed in SEEDS:
        print(f"{name}: fitting CNN seed {seed}", flush=True)
        model = fit("cnn", raw[train] / scale, targets[train], raw[val] / scale, targets[val], seed=seed,
                    device=device, epochs=CNN_EPOCHS, patience=CNN_PATIENCE)
        torch.save(model.state_dict(), out / f"cnn_{seed}.pt")
        json_write(out / f"cnn_{seed}.json", dict(best_epoch=model.best_epoch, config=model.config, history=model.history))

    # All models and validation choices are fixed before scoring the archived test images.
    test_images = raw[test]
    predictions, timings = {}, []
    for (method, seed), predict in predictors.items():
        predictions[method, seed] = predict(test_images)
        if not method.endswith("_bounded"):
            timings.append(dict(method=method, seed=seed, device="cpu", **latency(predict, test_images, repeats=3)))
    for seed in SEEDS:
        state = torch.load(out / f"cnn_{seed}.pt", weights_only=True, map_location="cpu")
        for target_device in dict.fromkeys((str(device), "cpu")):
            model = FittedRegressor.from_state_dict(state, device=target_device)

            def predict(images):
                return model.predict(images / scale).clip(0, PHYSICAL_MAX)

            if target_device == str(device):
                predictions["cnn", seed] = predict(test_images)
            timings.append(dict(method="cnn", seed=seed, device=target_device, **latency(predict, test_images, repeats=3)))
    csv_write(out / "inference_time.csv", timings)
    report(out, targets[test], dataset.ids[test], dataset.grid[test], low, high, groups, predictions)
    print(f"{name}: scored {len(test)} archived EHT observations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset = load_dataset(ROOT / "data/dataset.zip")
    for name in OFFSETS:
        run_rectangle(dataset, name, args.out / name, torch.device(args.device))


if __name__ == "__main__":
    main()
