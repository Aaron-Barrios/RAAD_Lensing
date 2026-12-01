"""Run the archived-image spin and inclination benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from .baselines import fit_predict
from .data import load_dataset, make_split, write_split
from .report import CONDITIONS, csv_write, score_predictions


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("random", "spin_gap", "inclination_gap")
METHODS = {
    "clean": ("median", "nearest", "moments"),
    "gaussian": ("median", "nearest", "moments", "corners"),
    "eht": ("median", "nearest", "moments", "corners", "asymmetry", "shape"),
}


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_split(dataset, split_name, out, args, train_model):
    split = make_split(dataset, split_name)
    train = split["train"]
    validation = split["validation"]
    test = split["test"]
    scale = float(np.median(dataset.images["clean"][train].max(axis=(1, 2))))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Clean training median peak must be finite and positive")
    images = {condition: dataset.images[condition] / scale for condition in CONDITIONS}

    out.mkdir(parents=True, exist_ok=False)
    write_split(out / "split.csv", dataset, split)
    csv_write(out / "observation_provenance.csv", [
        dict(simulation_id=simulation_id, archive_file=filename, gaussian_noise_std=noise_std,
             eht_observation_seed=eht_seed, pixel_size_uas=psize)
        for simulation_id, filename, noise_std, eht_seed, psize in
        zip(dataset.ids, dataset.files, dataset.noise_std, dataset.eht_seed, dataset.psize_uas)
    ])
    target_ranges = {}
    for partition, indices in split.items():
        if len(indices):
            targets = dataset.targets[indices]
            target_ranges[partition] = dict(zip(
                ("spin", "inclination_deg"), np.stack((targets.min(axis=0), targets.max(axis=0)), axis=1).tolist(),
            ))
    source_dir = Path(__file__).resolve().parent
    source_hashes = {
        name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
        for name in ("run.py", "data.py", "baselines.py", "model.py", "report.py")
    }
    config = dict(
        split=split_name, counts={key: len(indices) for key, indices in split.items()},
        target_ranges=target_ranges, source_sha256=source_hashes,
        data=str(args.data.resolve()), archive_sha256=dataset.archive_sha256,
        dataset_sha256=dataset.dataset_sha256, intensity_scale=scale, architecture=args.architecture,
        seeds=[] if train_model is None else args.seeds, epochs=args.epochs, patience=args.patience,
        device=args.device, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        observation="One existing archived realization per simulation and condition",
        gaussian_archive_rng="NumPy default_rng(2026) advanced in archive index order",
    )
    json_write(out / "config.json", config)

    print(f"{split_name}: fitting archived-image baselines", flush=True)
    runs = {}
    for condition, methods in METHODS.items():
        for name in methods:
            runs[name, condition, condition, None] = fit_predict(
                name, images[condition][train], dataset.targets[train], images[condition][test],
                train_ids=dataset.ids[train],
            )
    score_predictions(out, dataset, test, runs, args.architecture)
    if train_model is None:
        return

    import torch

    config.update(torch=str(torch.__version__), hardware=(torch.cuda.get_device_name(args.device)
                                                           if args.device.startswith("cuda") else platform.processor()))
    json_write(out / "config.json", config)
    for train_on in CONDITIONS:
        for seed in args.seeds:
            print(f"{split_name}: training {args.architecture} on {train_on}, seed {seed}", flush=True)
            model = train_model(
                args.architecture, images[train_on][train], dataset.targets[train],
                images[train_on][validation], dataset.targets[validation], seed=seed, device=args.device,
                epochs=args.epochs, patience=args.patience,
            )
            stem = f"{args.architecture}_{train_on}_{seed}"
            torch.save(model.state_dict(), out / f"{stem}.pt")
            json_write(out / f"{stem}.json", dict(best_epoch=model.best_epoch, config=model.config,
                                                 history=model.history, train_on=train_on))
            for test_on in CONDITIONS:
                runs[args.architecture, train_on, test_on, seed] = model.predict(images[test_on][test])
            print(f"{split_name}: {stem} saved, best epoch {model.best_epoch}", flush=True)
    score_predictions(out, dataset, test, runs, args.architecture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset.zip")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for distinct split subdirectories")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--architecture", choices=("cnn", "cnn_shared", "mlp", "residual"), default="cnn")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Split names and model seeds must be distinct")
    if not 1 <= args.epochs <= 150 or args.patience <= 0 or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use 1–150 epochs, positive patience, and model seeds in [0, 2**32)")
    for split in args.splits:
        if (args.out / split).exists():
            parser.error(f"Output already exists for {split}. Choose a new output directory.")

    train_model = None
    if not args.baseline_only:
        import torch
        from .model import fit

        if args.device == "auto":
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        train_model = fit
    dataset = load_dataset(args.data)
    for split in args.splits:
        run_split(dataset, split, args.out / split, args, train_model)


if __name__ == "__main__":
    main()
