"""Compare indexed forward search and the tuned CNN on archived degraded images."""

import argparse
import csv
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from .catalog import pooled
from .data import load_dataset, make_split, write_split
from .extrapolation_models import fit_features, neural_forward, rbf_models
from .model import FittedRegressor, _deterministic_algorithms
from .report import TARGETS, csv_write, metrics
from .run import ROOT, json_write


SEEDS = (0, 1, 2)
WIDTHS = (96, 192)
STEPS = (800, 1600, 3200, 6400)
POWERS = (0., .25, .5)
CONDITION_NAMES = {"gaussian": "Gaussian", "eht": "EHT-style"}


def indexed_search(grid, templates, weights):
    """Build the index once and accept batches of PCA features."""
    tree = cKDTree(templates * weights)

    def query(features):
        return grid[tree.query(features * weights, workers=1)[1]]

    return query


def select_index(candidates, grid, val_features, val_targets, feature_std):
    rows = []
    best_score = float("inf")
    for options, model in candidates:
        templates = model(grid)[:, 0, :]
        for power in POWERS:
            weights = np.maximum(feature_std, 1e-12) ** -power
            setup = perf_counter()
            index = indexed_search(grid, templates, weights)
            index_ms = (perf_counter() - setup) * 1000
            validation = index(val_features)
            score = float(abs(validation - val_targets).mean(axis=0).sum())
            row = dict(**options, weighting_power=power, validation_score=score, index_setup_ms=index_ms)
            rows.append(row)
            if score < best_score:
                best_score = score
                best = (index, templates, weights, row, model)
    return best, rows


def latency(predict, images, *, repeats=5):
    """Time warmed requests from in-memory archived pixels to host predictions."""
    for image in images[:16]:
        predict(image[None])
    predict(images)
    single, batch = [], []
    order = np.random.default_rng(2026)
    for repeat in range(repeats):
        for pos in order.permutation(len(images)):
            start = perf_counter()
            predict(images[pos:pos + 1])
            single.append((perf_counter() - start) * 1000)
        start = perf_counter()
        predict(images)
        batch.append((perf_counter() - start) * 1000)
    return dict(batch_size=len(images), samples=len(single), single_median_ms=np.median(single),
                single_p95_ms=np.percentile(single, 95), batch_median_ms_all=np.median(batch),
                batch_median_ms_per_image=np.median(batch) / len(images))


def save_scores(out, truth, ids, predictions):
    scores, individual, paired = [], [], []
    errors = {}
    for (method, seed), values in predictions.items():
        mae, r2 = metrics(truth, values)
        errors[method, seed] = abs(values - truth)
        for target, error, coefficient in zip(TARGETS, mae, r2):
            scores.append(dict(method=method, seed=seed, target=target, mae=error, r2=coefficient))
        for sid, label, pred in zip(ids, truth, values):
            individual.append(dict(method=method, seed=seed, simulation_id=sid, spin=label[0], inclination_deg=label[1],
                                   spin_pred=pred[0], inclination_pred_deg=pred[1], spin_abs_error=abs(pred[0]-label[0]),
                                   inclination_abs_error_deg=abs(pred[1]-label[1])))
    grouped = {method: np.stack([errors[method, seed] for seed in SEEDS])
               for method in ("cnn", "neural_forward")}
    grouped["thin_plate"] = errors["thin_plate", None]
    draws = np.random.default_rng(2026).integers(len(ids), size=(5000, len(ids)))
    for method, reference in (("neural_forward", "cnn"), ("thin_plate", "cnn"), ("neural_forward", "thin_plate")):
        delta = grouped[reference] - grouped[method]
        by_id = delta.mean(axis=0)
        bounds = np.percentile(by_id[draws].mean(axis=1), [2.5, 97.5], axis=0)
        for idx, target in enumerate(TARGETS):
            seed_deltas = delta[:, :, idx].mean(axis=1)
            paired.append(dict(method=method, reference=reference, target=target, gain=by_id[:, idx].mean(),
                               lo95=bounds[0, idx], hi95=bounds[1, idx], seed_min=seed_deltas.min(),
                               seed_max=seed_deltas.max(), n_test=len(ids)))
    csv_write(out / "scores.csv", scores)
    csv_write(out / "predictions.csv", individual)
    csv_write(out / "paired_gains.csv", paired)


def reference_predictions(rows, condition, ids, truth):
    labels = dict(zip(ids, map(tuple, truth), strict=True))
    expected = {}
    for row in rows:
        if row["condition"] != condition or row["arm"] != "long_control":
            continue
        seed, sid = int(row["seed"]), int(row["simulation_id"])
        if (seed not in SEEDS or (seed, sid) in expected
                or labels.get(sid) != (float(row["spin"]), float(row["inclination_deg"]))):
            raise ValueError(f"Unexpected or duplicate reference prediction for {condition}, seed {seed}, ID {sid}")
        expected[seed, sid] = float(row["spin_pred"]), float(row["inclination_pred_deg"])
    if len(expected) != len(SEEDS) * len(ids):
        raise ValueError(f"Incomplete CNN reference for {condition}")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT / "data/regression-results/cnn-tuning")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--condition", choices=tuple(CONDITION_NAMES), default="gaussian")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    dataset = load_dataset(ROOT / "data/dataset.zip")
    baseline = json.loads((args.reference / "config.json").read_text(encoding="utf-8"))
    if dataset.dataset_sha256 != baseline["dataset_sha256"]:
        raise ValueError("Tuned CNN archive differs from this archive")
    split = make_split(dataset, "random")
    train, val, test = (split[key] for key in ("train", "validation", "test"))
    args.out.mkdir(parents=True, exist_ok=False)
    write_split(args.out / "split.csv", dataset, split)
    if (args.reference / "split.csv").read_bytes() != (args.out / "split.csv").read_bytes():
        raise ValueError("Tuned CNN split differs from this split")

    scale = baseline["scale"]
    raw = dataset.images[args.condition]
    scaled_train, scaled_val = raw[train] / scale, raw[val] / scale
    start = perf_counter()
    template, encode, center, basis = fit_features([scaled_train])
    feature_ms = (perf_counter() - start) * 1000
    low, high = dataset.targets[train].min(axis=0), dataset.targets[train].max(axis=0)
    span = high - low
    coordinates = (dataset.targets - low) / span
    axis = np.linspace(0, 1, 401)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    validation = encode(scaled_val)
    feature_std = template[0].std(axis=0)

    with (args.reference / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
        expected = reference_predictions(csv.DictReader(stream), args.condition, dataset.ids[test], dataset.targets[test])
    json_write(args.out / "config.json", dict(dataset_sha256=dataset.dataset_sha256, scale=scale,
                                              condition=args.condition, cnn_reference_arm="long_control",
                                              archive_sha256=dataset.archive_sha256, seeds=SEEDS, grid_size=len(grid),
                                              bounds=[low.tolist(), high.tolist()], widths=WIDTHS, steps=STEPS, powers=POWERS,
                                              device=str(device), pca_fit_ms=feature_ms, cpu=platform.processor(),
                                              gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                              torch=str(torch.__version__), feature_count=24))
    candidates, setup_rows, fitted = [], [], {}
    for method, seed in [("thin_plate", None), *(("neural_forward", seed) for seed in SEEDS)]:
        print(f"Selecting {method}, seed {seed}", flush=True)
        start = perf_counter()
        if method == "thin_plate":
            models = (({"smoothing": option}, model) for option, model in rbf_models(coordinates[train], template))
        else:
            models = ((dict(width=width, steps=step), model) for width in WIDTHS
                      for step, model in neural_forward(coordinates[train], template, seed, device,
                                                        width=width, checkpoints=STEPS))
        with _deterministic_algorithms(device):
            best, rows = select_index(models, grid, validation, coordinates[val], feature_std)
        index, templates, weights, chosen, _ = best
        selection_seconds = perf_counter() - start
        record = dict(method=method, seed=seed)
        candidates.extend(dict(**record, width=row.get("width"), steps=row.get("steps"),
                               smoothing=row.get("smoothing"), weighting_power=row["weighting_power"],
                               validation_score=row["validation_score"], selected=row is chosen) for row in rows)
        setup_rows.append(dict(**record, validation_search_seconds=selection_seconds,
                               selected_index_ms=chosen["index_setup_ms"], pca_fit_ms=feature_ms))
        name = method if seed is None else f"{method}_{seed}"
        np.savez_compressed(args.out / f"{name}_catalog.npz", grid=grid, templates=templates, weights=weights,
                            feature_center=center, feature_basis=basis, scale=scale, low=low, span=span)

        def predict(images, *, index=index):
            return index(encode(images / scale)) * span + low

        fitted[method, seed] = predict
        print(f"  {chosen}", flush=True)
    csv_write(args.out / "validation_candidates.csv", candidates)
    csv_write(args.out / "setup_time.csv", setup_rows)

    # No test prediction or timing is collected until all forward settings are frozen.
    predictions, timings = {}, []
    for seed in SEEDS:
        state = torch.load(args.reference / f"{args.condition}_long_control_{seed}.pt",
                           map_location="cpu", weights_only=True)
        if state["config"]["seed"] != seed or state["config"]["architecture"] != "cnn":
            raise ValueError("Unexpected CNN checkpoint")
        for target_device in dict.fromkeys((str(device), "cpu")):
            model = FittedRegressor.from_state_dict(state, device=target_device)

            def cnn_predict(images):
                return model.predict(images / scale)

            if target_device == str(device):
                values = cnn_predict(raw[test])
                bound = np.array([expected[seed, sid] for sid in dataset.ids[test]])
                np.testing.assert_allclose(values, bound, rtol=0, atol=2e-5)
                predictions["cnn", seed] = bound
            timings.append(dict(method="cnn", seed=seed, device=target_device, **latency(cnn_predict, raw[test])))
    for (method, seed), predict in fitted.items():
        predictions[method, seed] = predict(raw[test])
        timings.append(dict(method=method, seed=seed, device="cpu", **latency(predict, raw[test])))
    save_scores(args.out, dataset.targets[test], dataset.ids[test], predictions)
    csv_write(args.out / "inference_time.csv", timings)
    print(f"Scored {len(test)} paired archived {CONDITION_NAMES[args.condition]} test images", flush=True)


if __name__ == "__main__":
    main()
