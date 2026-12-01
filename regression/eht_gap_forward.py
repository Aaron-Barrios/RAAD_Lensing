"""Fit the archived EHT crop-24 forward controls on the frozen buffered gaps."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_dataset, make_split, write_split
from .extrapolation_models import fit_features, neural_forward, rbf_models
from .interpolation_search import POWERS, SEEDS, STEPS, WIDTHS, select_index
from .model import _deterministic_algorithms
from .report import csv_write
from .run import ROOT, json_write


RESULTS = ROOT / "data" / "regression-results"
SPLITS = ("spin_gap", "inclination_gap")


def run_split(dataset, name, reference, out, device):
    manifest = reference / "split.csv"
    config = json.loads((reference / "config.json").read_text(encoding="utf-8"))
    if (config["archive_sha256"], config["dataset_sha256"]) != (dataset.archive_sha256, dataset.dataset_sha256):
        raise ValueError(f"Reference archive mismatch in {reference}")
    split = make_split(dataset, name)
    train, val, test = (split[partition] for partition in ("train", "validation", "test"))
    out.mkdir(parents=True, exist_ok=False)
    write_split(out / "split.csv", dataset, split)
    if (out / "split.csv").read_bytes() != manifest.read_bytes():
        raise ValueError(f"Frozen split differs from {manifest}")

    scale = config["intensity_scale"]
    raw = dataset.images["eht"]
    templates, encode, _, _ = fit_features([raw[train] / scale])
    labels = dataset.targets
    low = labels[train].min(axis=0)
    span = np.ptp(labels[train], axis=0)
    coords = (labels - low) / span
    axis = np.linspace(0, 1, 401)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    validation = encode(raw[val] / scale)
    feature_std = templates[0].std(axis=0)
    settings, selected = [], {}
    for method, seed in (("thin_plate", None), *(("neural_forward", seed) for seed in SEEDS)):
        print(f"{name}: select {method}, seed {seed}", flush=True)
        if seed is None:
            candidates = ((dict(smoothing=value), model) for value, model in rbf_models(coords[train], templates))
        else:
            candidates = ((dict(width=width, steps=step), model) for width in WIDTHS for step, model in
                          neural_forward(coords[train], templates, seed, device, width=width, checkpoints=STEPS))
        with _deterministic_algorithms(device):
            best, rows = select_index(candidates, grid, validation, coords[val], feature_std)
        index, _, _, chosen, _ = best
        selected[method, seed] = index
        settings.extend(dict(method=method, seed=seed, width=row.get("width"), steps=row.get("steps"),
                             smoothing=row.get("smoothing"), weighting_power=row["weighting_power"],
                             validation_score=row["validation_score"], selected=row is chosen) for row in rows)
    csv_write(out / "validation_candidates.csv", settings)
    json_write(out / "config.json", dict(split=name, split_source=str(manifest), condition="eht",
                                         archive_sha256=dataset.archive_sha256, dataset_sha256=dataset.dataset_sha256,
                                         scale=scale, low=low.tolist(), span=span.tolist(), grid_size=len(grid),
                                         feature_count=templates.shape[-1], widths=WIDTHS, steps=STEPS,
                                         powers=POWERS, seeds=SEEDS, device=str(device), torch=str(torch.__version__)))

    # Test images enter the pipeline only after all choices have been recorded.
    features = encode(raw[test] / scale)
    predictions = []
    for (method, seed), index in selected.items():
        estimates = index(features) * span + low
        if not np.isfinite(estimates).all():
            raise ValueError(f"Non-finite predictions from {method}, seed {seed}")
        for identifier, truth, estimate in zip(dataset.ids[test], labels[test], estimates, strict=True):
            predictions.append(dict(method=method, seed=seed, simulation_id=identifier, spin=truth[0],
                                    inclination_deg=truth[1], spin_pred=estimate[0],
                                    inclination_pred_deg=estimate[1]))
    csv_write(out / "predictions.csv", predictions)
    print(f"{name}: saved {len(predictions)} predictions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "eht-gap-forward")
    parser.add_argument("--reference", type=Path, default=RESULTS / "archive-cnn")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits) or any((args.out / name).exists() for name in args.splits):
        parser.error("Use distinct splits and fresh output directories.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(1)
    dataset = load_dataset(ROOT / "data" / "dataset.zip")
    for name in args.splits:
        run_split(dataset, name, args.reference / name, args.out / name, device)


if __name__ == "__main__":
    main()
