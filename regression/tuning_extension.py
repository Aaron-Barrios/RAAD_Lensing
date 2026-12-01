"""Check the validation-budget ceiling of the selected clean warmup recipe."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_dataset, make_split, write_split
from .model import fit
from .report import TARGETS, csv_write, metrics
from .run import ROOT, json_write
from .tune import Candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = json.loads((args.search / "config.json").read_text(encoding="utf-8"))
    selected = json.loads((args.search / "selected.json").read_text(encoding="utf-8"))
    recipe = Candidate(**selected["clean"])
    dataset = load_dataset(ROOT / "data/dataset.zip")
    if dataset.dataset_sha256 != config["dataset_sha256"]:
        raise ValueError("Extension dataset differs from the optimizer search")
    split = make_split(dataset, "random")
    train, val, test = (split[key] for key in ("train", "validation", "test"))
    images = dataset.images["clean"] / config["scale"]
    args.out.mkdir(parents=True, exist_ok=False)
    write_split(args.out / "split.csv", dataset, split)
    if (args.out / "split.csv").read_bytes() != (args.search / "split.csv").read_bytes():
        raise ValueError("Extension split differs from the optimizer search")

    summary, predictions, scores = [], [], []
    for seed in range(3):
        reference = torch.load(args.search / f"clean_tuned_{seed}.pt", map_location="cpu", weights_only=True)
        fitted = fit("cnn", images[train], dataset.targets[train], images[val], dataset.targets[val],
                     seed=seed, device=args.device, epochs=750, patience=200, **asdict(recipe))
        if fitted.history[:len(reference["history"])] != reference["history"]:
            raise ValueError(f"Extension no longer reproduces the original trajectory for seed {seed}")
        earlier = reference["history"][reference["best_epoch"] - 1]["validation_loss"]
        current = fitted.history[fitted.best_epoch - 1]["validation_loss"]
        summary.append(dict(seed=seed, previous_epoch=reference["best_epoch"], best_epoch=fitted.best_epoch,
                            epochs_run=len(fitted.history), previous_val_mse=earlier, val_mse=current))
        json_write(args.out / f"seed_{seed}.json", dict(config=fitted.config, history=fitted.history))
        torch.save(fitted.state_dict(), args.out / f"seed_{seed}.pt")
        pred = fitted.predict(images[test])
        mae, r2 = metrics(dataset.targets[test], pred)
        for axis, target in enumerate(TARGETS):
            scores.append(dict(seed=seed, target=target, mae=mae[axis], r2=r2[axis],
                               rmse=np.sqrt(np.mean((pred[:, axis] - dataset.targets[test, axis]) ** 2))))
        for sid, labels, values in zip(dataset.ids[test], dataset.targets[test], pred):
            predictions.append(dict(seed=seed, simulation_id=sid, spin=labels[0], inclination_deg=labels[1],
                                    spin_pred=values[0], inclination_pred_deg=values[1]))
        csv_write(args.out / "validation.csv", summary)
        csv_write(args.out / "test_predictions.csv", predictions)
        csv_write(args.out / "test_scores.csv", scores)
        print(f"clean extension seed {seed}: {reference['best_epoch']} to {fitted.best_epoch}, "
              f"validation MSE {earlier:.6g} to {current:.6g}", flush=True)


if __name__ == "__main__":
    main()
