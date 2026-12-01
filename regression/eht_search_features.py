"""Matched EHT forward feature and kernel-initialized correction studies."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .autoencoder_studies import exterior_groups
from .catalog import candidate_grid
from .data import load_dataset
from .eht_extrapolation import PHYSICAL_MAX, region_masks
from .eht_rival import kernel_predict, multiscale_features, read_split
from .extrapolation_challenge import OFFSETS
from .extrapolation_models import neural_forward, rbf_models, tangent_extension
from .interpolation_search import SEEDS, STEPS, WIDTHS, indexed_search, select_index
from .model import _deterministic_algorithms
from .report import TARGETS, csv_write
from .run import ROOT, json_write


SPLITS = ("random", "central", "shifted")
ARMS = ("multiscale24", "kernel_projection")
CORRECTIONS = tuple(product((.001, .01, .1, 1.), (.25, .5, 1.)))


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def align_predictions(rows, ids, truth, methods):
    expected = set(map(int, ids))
    labels = dict(zip(ids, map(tuple, truth), strict=True))
    groups = {}
    for r in rows:
        if r["method"] not in methods:
            continue
        key = (r["method"], int(r["seed"]) if r["seed"] else None)
        sid = int(r["simulation_id"])
        data = groups.setdefault(key, {})
        if sid in data or labels.get(sid) != (float(r["spin"]), float(r["inclination_deg"])):
            raise ValueError(f"Misaligned prediction for {key}, ID {sid}")
        data[sid] = float(r["spin_pred"]), float(r["inclination_pred_deg"])
    if {method for method, _ in groups} != set(methods) or any(set(group) != expected for group in groups.values()):
        raise ValueError("Incomplete prediction set")
    return {key: np.array([data[sid] for sid in ids]) for key, data in groups.items()}


def correction_geometry(model, q, features, weights, lo, hi):
    """Compute the locally linear weighted residual at the initial estimate."""
    q = q.clip(lo, hi)

    def predict(rows):
        return model(rows)[:, 0, :] * weights

    initial = predict(q)
    residual = features * weights - initial
    columns = []
    for direction in np.eye(2) * .001:
        plus, minus = (q + direction).clip(lo, hi), (q - direction).clip(lo, hi)
        columns.append((predict(plus) - predict(minus)) / ((plus - minus) @ (direction / .001))[:, None])
    jacobian = np.stack(columns, axis=-1)
    gram = jacobian.transpose(0, 2, 1) @ jacobian
    rhs = (jacobian.transpose(0, 2, 1) @ residual[:, :, None])
    return SimpleNamespace(q=q, lo=lo, hi=hi, gram=gram, rhs=rhs, residual=residual,
                           predict=predict, target=features * weights)


def one_correction(local, ridge, damping):
    strength = np.maximum(np.trace(local.gram, axis1=1, axis2=2) / 2, 1e-16) * ridge
    step = np.linalg.solve(local.gram + strength[:, None, None] * np.eye(2), local.rhs)[:, :, 0]
    step *= np.minimum(1., .25 / np.maximum(abs(step).max(axis=1), 1e-16))[:, None]
    proposal = (local.q + damping * step).clip(local.lo, local.hi)
    old = np.square(local.residual).sum(axis=1)
    new = np.square(local.target - local.predict(proposal)).sum(axis=1)
    accepted = new < old - 1e-14 * np.maximum(old, 1e-16)
    return np.where(accepted[:, None], proposal, local.q), accepted, old, np.where(accepted, new, old)


def run_features(dataset, name, base, rival, out, device):
    folder = base / "eht-forward-search" if name == "random" else base / "eht-extrapolation" / name
    archive = json.loads((folder / "config.json").read_text())
    kernel_config = json.loads((rival / "config.json").read_text())
    if (archive["dataset_sha256"] != dataset.dataset_sha256
            or kernel_config["archive_sha256"] != dataset.archive_sha256
            or kernel_config["scale"] != archive["scale"]
            or (Path(kernel_config["split_source"]) / "split.csv").read_bytes() != (folder / "split.csv").read_bytes()):
        raise ValueError(f"Archive alignment differs for {name}")
    train, val, test = read_split(dataset, folder)
    out.mkdir(parents=True, exist_ok=False)
    (out / "split.csv").write_bytes((folder / "split.csv").read_bytes())
    labels = dataset.targets
    lo, span = labels[train].min(0), np.ptp(labels[train], axis=0)
    np.testing.assert_array_equal([lo, span], [kernel_config["low"], kernel_config["span"]])
    coords = (labels - lo) / span
    if name == "random":
        axis = np.linspace(0, 1, 401)
        bounded = extended = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        regions = {"random": np.ones(len(test), dtype=bool)}
        historical_methods = ("thin_plate", "neural_forward")
    else:
        bounded, extended = candidate_grid(lo, lo + span)
        regions = region_masks(exterior_groups(dataset.grid[test] - np.asarray(OFFSETS[name])))
        historical_methods = ("thin_plate", "neural_forward", "neural_tangent")
    historical = align_predictions(read_rows(folder / "predictions.csv"), dataset.ids[test], labels[test], historical_methods)
    archived_kernel = align_predictions(read_rows(rival / "predictions.csv"), dataset.ids[test], labels[test], ("kernel",))
    raw = multiscale_features(dataset.images["eht"] / archive["scale"])
    with np.load(rival / "kernel.npz", allow_pickle=False) as stored:
        kernel = dict(stored)
    initial = kernel_predict(raw, **kernel)
    physical = (initial * span + lo).clip(0, PHYSICAL_MAX) if name != "random" else initial * span + lo
    np.testing.assert_allclose(physical[test], archived_kernel["kernel", None], atol=1e-8, rtol=0)
    initial = (physical - lo) / span
    center = raw[train].mean(axis=0)
    _, _, right = np.linalg.svd(raw[train] - center, full_matrices=False)
    features = {"multiscale24": (raw - center) @ right[:24].T,
                "kernel_projection": (raw - kernel["center"]) @ kernel["basis"]}
    rows, predictions, retained = [], {("kernel", None): physical[test]}, {}
    predictions.update({(f"central24_{method}", seed): pred for (method, seed), pred in historical.items()})
    for arm, values in features.items():
        templates = values[None, train, :]
        for method, seed in [("thin_plate", None), *(("neural_forward", seed) for seed in SEEDS)]:
            print(f"features {name}: {arm} {method}, seed {seed}", flush=True)
            if seed is None:
                candidates = ((dict(smoothing=value), model) for value, model in rbf_models(coords[train], templates))
            else:
                candidates = ((dict(width=width, steps=step), model) for width in WIDTHS for step, model in
                              neural_forward(coords[train], templates, seed, device, width=width, checkpoints=STEPS))
            with _deterministic_algorithms(device):
                best, selection = select_index(candidates, bounded, values[val], coords[val], values[train].std(0))
            _, _, weights, chosen, model = best
            rows.extend(dict(arm=arm, method=method, seed=seed, width=r.get("width"), steps=r.get("steps"),
                             smoothing=r.get("smoothing"), weighting_power=r["weighting_power"],
                             validation_score=r["validation_score"], selected=r is chosen) for r in selection)
            grid = indexed_search(extended, model(extended)[:, 0], weights)
            predictions[f"{arm}_{method}", seed] = (grid(values[test]) * span + lo).clip(0, PHYSICAL_MAX)
            if seed is not None and name != "random":
                tangent_grid = indexed_search(extended, tangent_extension(model, extended)[:, 0], weights)
                predictions[f"{arm}_neural_tangent", seed] = (tangent_grid(values[test]) * span + lo).clip(0, PHYSICAL_MAX)
            if seed is not None and arm == "kernel_projection":
                retained[seed] = (model, weights)
    csv_write(out / "feature_validation.csv", rows)
    json_write(out / "config.json", dict(split=name, dataset_sha256=dataset.dataset_sha256,
                                        bounded=len(bounded), extended=len(extended),
                                        feature_dimensions={k: v.shape[1] for k, v in features.items()}))
    feature_pairs = [(arm + "_" + method, "central24_" + method) for arm in ARMS for method in historical_methods]
    feature_pairs += [(arm + "_" + method, "kernel") for arm in ARMS for method in historical_methods]
    feature_pairs += [("kernel_projection_" + method, "multiscale24_" + method) for method in historical_methods]
    summarize(out, "features", dataset.ids[test], labels[test], regions, predictions, feature_pairs)
    return SimpleNamespace(name=name, out=out, ids=dataset.ids[test], truth=labels[test], val_truth=coords[val],
                           regions=regions, lo=lo, span=span, kernel_val=initial[val], kernel_test=initial[test],
                           features_val=features["kernel_projection"][val], features_test=features["kernel_projection"][test],
                           models=retained, baseline=physical[test], full=predictions)


def summarize(out, stage, ids, labels, regions, predictions, comparisons):
    individual, scores, pairs = [], [], []
    grouped = {}
    for (method, seed), pred in predictions.items():
        if pred.shape != labels.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for {method}, seed {seed}")
        error = abs(pred - labels)
        grouped.setdefault(method, []).append(error)
        for sid, true, estimate in zip(ids, labels, pred, strict=True):
            individual.append(dict(method=method, seed=seed, simulation_id=sid, spin=true[0], inclination_deg=true[1],
                                   spin_pred=estimate[0], inclination_pred_deg=estimate[1]))
        for region, mask in regions.items():
            for axis, target in enumerate(TARGETS):
                scores.append(dict(method=method, seed=seed, region=region, target=target, n=int(mask.sum()),
                                   mae=error[mask, axis].mean()))
    for region, mask in regions.items():
        count = int(mask.sum())
        draws = np.random.default_rng(2026).integers(count, size=(5000, count))
        for method, reference in comparisons:
            gains = (np.stack(grouped[reference]) - np.stack(grouped[method]))[:, mask]
            gains_by_id = gains.mean(axis=0)
            lo, hi = np.percentile(gains_by_id[draws].mean(axis=1), [2.5, 97.5], axis=0)
            for axis, target in enumerate(TARGETS):
                delta = gains_by_id[:, axis]
                pairs.append(dict(method=method, reference=reference, region=region, target=target, n=count,
                                  gain=delta.mean(), lo95=lo[axis], hi95=hi[axis],
                                  improved=int(np.sum(delta > 1e-8)), worsened=int(np.sum(delta < -1e-8)),
                                  unchanged=int(np.sum(abs(delta) <= 1e-8))))
    for kind, rows in (("predictions", individual), ("scores", scores), ("paired", pairs)):
        csv_write(out / f"{stage}_{kind}.csv", rows)


def run_corrections(run):
    print(f"correction {run.name}", flush=True)
    # The kernel can land just outside the interpolation search lattice. Use
    # physical bounds here so the correction starts at the exact kernel estimate.
    lo, hi = -run.lo / run.span, (PHYSICAL_MAX - run.lo) / run.span
    raw = [(seed, model, weights, correction_geometry(model, run.kernel_val, run.features_val, weights, lo, hi))
           for seed, (model, weights) in run.models.items()]
    trials = []
    for ridge, damping in CORRECTIONS:
        loss = np.mean([abs(one_correction(local, ridge, damping)[0] - run.val_truth).mean(axis=0).sum()
                        for _, _, _, local in raw])
        trials.append(dict(ridge=ridge, damping=damping, validation_score=loss))
    chosen = min(trials, key=lambda row: row["validation_score"])
    csv_write(run.out / "correction_validation.csv", [dict(**r, selected=r is chosen) for r in trials])
    predictions = {("kernel", None): run.baseline}
    details = []
    for seed, model, weights, _ in raw:
        local = correction_geometry(model, run.kernel_test, run.features_test, weights, lo, hi)
        fit, accepted, before, after = one_correction(local, chosen["ridge"], chosen["damping"])
        # A rejected update keeps the saved initializer exactly, including on the random split.
        updated = np.where(accepted[:, None], fit * run.span + run.lo, run.baseline)
        predictions["corrected", seed] = updated
        predictions["full_search", seed] = run.full["kernel_projection_neural_forward", seed]
        for sid, use, old, new, target, initial, estimate in zip(run.ids, accepted, before, after, run.truth, run.baseline, updated):
            gain = abs(initial - target) - abs(estimate - target)
            details.append(dict(simulation_id=sid, seed=seed, accepted=bool(use), feature_sse_before=old,
                                feature_sse_after=new, spin_gain=gain[0], inclination_gain_deg=gain[1]))
    csv_write(run.out / "correction_per_seed.csv", details)
    summarize(run.out, "correction", run.ids, run.truth, run.regions, predictions,
              [("corrected", "kernel"), ("full_search", "kernel"), ("corrected", "full_search")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dataset = load_dataset(ROOT / "data/dataset.zip")
    base = ROOT / "data/regression-results"
    runs = [run_features(dataset, name, base, base / "eht-rival-final" / name, args.out / name,
                         torch.device(args.device)) for name in args.splits]
    for run in runs:
        run_corrections(run)


if __name__ == "__main__":
    main()
