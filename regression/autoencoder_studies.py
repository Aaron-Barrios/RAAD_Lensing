"""Run the frozen central-block extrapolation and paired inclination-head studies."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .alignment import alignment, save_arrays, sha256
from .autoencoder import evaluate, fit, make_model
from .autoencoder_run import CONTROLLED, NOISE_SEED, TEST_DRAWS, VALIDATION, controlled_images, observation
from .catalog import fit_catalog
from .data import load_dataset, make_split, write_split
from .model import BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY
from .run import ROOT, json_write


STUDIES = {"extrapolation": {"direct": 0., "joint_1": 1., "joint_01": .1},
           "heads": {"joint_01": .1, "joint_01_separate": .1}}
CENTRAL = (6, 18)
HOLDOUT_SEED = 20261125
SEEDS = (0, 1, 2, 3, 4)
MARGINS = (-.1, .001, -.5, -.005)


def central_split(dataset):
    low, high = CENTRAL
    grid = dataset.grid
    inside = ((grid >= low) & (grid <= high)).all(axis=1)
    interior = ((grid > low) & (grid < high)).all(axis=1)
    order = np.random.default_rng(HOLDOUT_SEED).permutation(np.flatnonzero(interior))
    train = np.setdiff1d(np.flatnonzero(inside), order[:40])
    test = np.sort(np.concatenate((order[20:40], np.flatnonzero(~inside))))
    return dict(train=train, validation=np.sort(order[:20]), test=test, buffer=np.empty(0, dtype=int))


def exterior_groups(grid):
    low, high = CENTRAL
    distance = np.maximum(np.maximum(low - grid, grid - high), 0)
    spin, inc = distance.T
    groups = np.full(len(grid), "in_range", dtype="U24")
    for axis, other, name in ((spin, inc, "spin"), (inc, spin, "inclination")):
        groups[(other == 0) & (axis > 0) & (axis < 3)] = f"near_{name}"
        groups[(other == 0) & (axis >= 3)] = f"far_{name}"
    groups[(spin > 0) & (inc > 0)] = "mixed_both"
    groups[(spin > 0) & (spin < 3) & (inc > 0) & (inc < 3)] = "near_both"
    groups[(spin >= 3) & (inc >= 3)] = "far_both"
    return groups


def check_matched_heads(shared, separate):
    original, changed = shared.state_dict(), separate.state_dict()
    for key, tensor in original.items():
        if key.startswith(("regressor.2.", "regressor.4.")):
            continue
        other = key.replace("regressor.0.", "regressor.trunk.0.")
        if not torch.equal(tensor, changed[other]):
            raise RuntimeError(f"The paired initial weights differ at {key}")


def run_study(dataset, study, out, args):
    out.mkdir(parents=True, exist_ok=False)
    split = central_split(dataset) if study == "extrapolation" else make_split(dataset, "inclination_gap")
    train, validation, test = (split[name] for name in ("train", "validation", "test"))
    write_split(out / "split.csv", dataset, split)
    train_specs = [(case, draw) for draw in range(2) for case in CONTROLLED]
    val_specs = [(case, 2) for case in VALIDATION]
    test_specs = [(case, draw) for case, (_, noise) in CONTROLLED.items()
                  for draw in (range(3, 3 + TEST_DRAWS) if noise else (3,))]
    scale = float(np.median(dataset.images["clean"][train].max(axis=(1, 2))))
    blurred, noise_peak = controlled_images(dataset, train)
    low, high = dataset.targets[train].min(axis=0), dataset.targets[train].max(axis=0)
    device = torch.device(args.device)
    config = dict(study=study, epochs=args.epochs, patience=args.epochs if study == "heads" else 15,
                  seeds=args.seeds, controlled=CONTROLLED, train_specs=train_specs, validation_specs=val_specs,
                  test_specs=test_specs, scale=scale, noise_peak=noise_peak, noise_seed=NOISE_SEED,
                  holdout_seed=HOLDOUT_SEED, train_min=low.tolist(), train_max=high.tolist(),
                  catalog_domain=[[0, 1], [0, 90]], methods=STUDIES[study], head_margins=MARGINS,
                  archive_sha256=dataset.archive_sha256, dataset_sha256=dataset.dataset_sha256,
                  torch=str(torch.__version__), device=str(device), batch_size=BATCH_SIZE,
                  learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                  source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                 ("autoencoder_studies.py", "autoencoder.py", "autoencoder_run.py",
                                  "catalog.py", "alignment.py", "data.py", "model.py")})
    json_write(out / "config.json", config)
    keys = alignment(dataset.ids[test], dataset.ids[validation], test_specs, val_specs)

    def pixels(specs, rows):
        return np.stack([observation(dataset, blurred, noise_peak, case, draw, rows) for case, draw in specs]) / scale

    test_images = pixels(test_specs, test)
    val_images = pixels(val_specs, validation)
    save_arrays(out / "observations.npz", keys, inputs=test_images, clean=dataset.images["clean"][test] / scale,
                ids=dataset.ids[test], targets=dataset.targets[test], validation_targets=dataset.targets[validation],
                grid=dataset.grid[test])
    train_x = torch.as_tensor(pixels(train_specs, train)[:, :, None], device=device)
    val_x = torch.as_tensor(val_images[:, :, None], device=device)
    test_x = torch.as_tensor(test_images[:, :, None], device=device)
    clean = torch.as_tensor(dataset.images["clean"][:, None] / scale, device=device)
    train_ids, val_ids = (torch.as_tensor(rows, device=device) for rows in (train, validation))

    for seed in args.seeds:
        models = {method: make_model(method, seed, device) for method in STUDIES[study]}
        if study == "heads":
            check_matched_heads(models["joint_01"], models["joint_01_separate"])
        for method, weight in STUDIES[study].items():
            model = models.pop(method)
            started = monotonic()
            print(f"{study} seed {seed}: {method}", flush=True)
            fitted = fit(model, (train_x, train_ids, None), (val_x, val_ids, None), dataset.targets, clean,
                         seed=seed, epochs=args.epochs, patience=config["patience"], reconstruction_weight=weight)
            pred, restored = evaluate(model, test_x)
            val_pred, _ = evaluate(model, val_x)
            arrays = dict(predictions=pred.cpu().numpy() * fitted.std + fitted.mean,
                          validation_predictions=val_pred.cpu().numpy() * fitted.std + fitted.mean)
            if restored is not None:
                arrays["restoration"] = restored[:, :, 0].cpu().numpy()
            stem = out / f"{method}_{seed}"
            metadata = dict(method=method, seed=seed, history=fitted.history, best_epoch=fitted.best_epoch,
                            parameter_count=sum(p.numel() for p in model.parameters()), mean=fitted.mean.tolist(),
                            std=fitted.std.tolist(), image_power=fitted.image_power,
                            paired_initialization_verified=study == "heads")
            torch.save({"state": {key: value.cpu() for key, value in model.state_dict().items()}, **metadata},
                       stem.with_suffix(".pt"))
            json_write(stem.with_suffix(".json"), metadata)
            save_arrays(stem.with_suffix(".npz"), keys, **arrays)
            print(f"{study} seed {seed}: {method} finished in {monotonic() - started:.1f}s, "
                  f"best epoch {fitted.best_epoch}/{len(fitted.history)}", flush=True)

    if study == "extrapolation":
        print("Fitting bounded and extrapolating catalogs", flush=True)
        predict, metadata = fit_catalog([images[train] / scale for images in blurred.values()],
                                        dataset.images["clean"][train] / scale, dataset.targets[train],
                                        val_images, dataset.targets[validation])
        for method in ("catalog_bounded", "catalog_extended"):
            extend = method == "catalog_extended"
            pred, restored = predict(test_images, extrapolate=extend)
            val_pred, _ = predict(val_images, extrapolate=extend)
            save_arrays(out / f"{method}.npz", keys, predictions=pred, restoration=restored,
                        validation_predictions=val_pred)
        json_write(out / "catalog.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset.zip")
    parser.add_argument("--study", nargs="+", choices=STUDIES, default=list(STUDIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 150 or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use 1–150 epochs and seeds in [0, 2**32).")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.study)) != len(args.study):
        parser.error("Study names and seeds must be distinct.")
    if any((args.out / study).exists() for study in args.study):
        parser.error("Study output already exists. Choose a new output directory.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    dataset = load_dataset(args.data)
    for study in args.study:
        run_study(dataset, study, args.out / study, args)


if __name__ == "__main__":
    main()
