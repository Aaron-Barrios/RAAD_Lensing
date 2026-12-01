"""Tune the archived-image two-head CNN on the original random validation split."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import load_dataset, make_split, write_split
from .model import FittedRegressor, fit
from .report import CONDITIONS, TARGETS, csv_write, metrics
from .run import ROOT, json_write


@dataclass(frozen=True)
class Candidate:
    schedule: str
    learning_rate: float
    weight_decay: float = 1e-4


CONTROL = Candidate("constant", 1e-3)
SCREEN = tuple(Candidate("constant", lr) for lr in (.0003, .001, .002, .003, .006, .01)) + tuple(
    Candidate(schedule, lr)
    for schedule, rates in (("step", (.001, .003, .006)), ("cosine", (.001, .003)),
                            ("warm_cosine", (.003, .006, .01)))
    for lr in rates
)
BUDGETS = {"screen": (40, 40), "refine": (210, 95), "final": (450, 145)}
MILESTONES = (30, 40, 60, 100, 150, 210, 300, 450)


def best_by_budget(history, budgets=MILESTONES):
    for budget in budgets:
        best = min(history[:budget], key=lambda row: row["validation_loss"])
        yield dict(budget=budget, reached=len(history) >= budget, epoch=best["epoch"],
                   validation_loss=best["validation_loss"])


def compare_predictions(out, *, trials, archived, test_ids, truth):
    historical = {}
    for row in archived:
        if row["method"] != "cnn" or row["train_on"] != row["test_on"]:
            continue
        condition, seed, sid = row["test_on"], int(row["model_seed"]), int(row["simulation_id"])
        historical[condition, seed, sid] = float(row["spin_pred"]), float(row["inclination_pred_deg"])
    predictions, scores, differences = [], [], []
    draws = np.random.default_rng(2026).integers(len(truth), size=(3000, len(truth)))
    for condition in CONDITIONS:
        original = np.array([[historical[condition, seed, sid] for sid in test_ids] for seed in range(3)])
        original_error = abs(original - truth)
        for arm in ("original", "long_control", "tuned"):
            values = original if arm == "original" else np.stack([trials[condition, arm, seed] for seed in range(3)])
            for seed, prediction in enumerate(values):
                mae, r2 = metrics(truth, prediction)
                for axis, target in enumerate(TARGETS):
                    scores.append(dict(condition=condition, arm=arm, seed=seed, target=target, mae=mae[axis],
                                       rmse=np.sqrt(((prediction[:, axis] - truth[:, axis]) ** 2).mean()),
                                       r2=r2[axis]))
                for sid, label, result in zip(test_ids, truth, prediction):
                    predictions.append(dict(condition=condition, arm=arm, seed=seed, simulation_id=sid,
                                            spin=label[0], inclination_deg=label[1], spin_pred=result[0],
                                            inclination_pred_deg=result[1]))
            if arm == "original":
                continue
            refs = {"original": original_error}
            if arm == "tuned":
                refs["long_control"] = abs(np.stack([trials[condition, "long_control", seed] for seed in range(3)]) - truth)
            for reference, errors in refs.items():
                delta = errors - abs(values - truth)
                by_id = delta.mean(axis=0)
                interval = np.percentile(by_id[draws].mean(axis=1), [2.5, 97.5], axis=0)
                for axis, target in enumerate(TARGETS):
                    differences.append(dict(condition=condition, arm=arm, reference=reference, target=target,
                                            gain=by_id[:, axis].mean(), lo95=interval[0, axis],
                                            hi95=interval[1, axis], seed_min=delta.mean(axis=1)[:, axis].min(),
                                            seed_max=delta.mean(axis=1)[:, axis].max()))
    csv_write(out / "test_predictions.csv", predictions)
    csv_write(out / "test_scores.csv", scores)
    csv_write(out / "test_paired_gains.csv", differences)


def validation_rank(condition, candidates, seed_scores):
    return sorted(candidates, key=lambda candidate: (np.mean(seed_scores[condition, candidate]),
                                                     candidate.schedule, candidate.learning_rate,
                                                     candidate.weight_decay))


def score_saved(out, original, dataset, inputs, test, device):
    winners = json.loads((out / "selected.json").read_text(encoding="utf-8"))
    trials = {}
    for condition in CONDITIONS:
        for seed in range(3):
            # A constant-optimizer winner is the same fitted model as the long control.
            paths = {arm: out / f"{condition}_{arm}_{seed}.pt" for arm in ("long_control", "tuned")}
            if Candidate(**winners[condition]) == CONTROL:
                paths["tuned"] = paths["long_control"]
            for path in dict.fromkeys(paths.values()):
                state = torch.load(path, weights_only=True, map_location="cpu")
                model = FittedRegressor.from_state_dict(state, device=device)
                values = model.predict(inputs[condition][test])
                for arm, checkpoint in paths.items():
                    if checkpoint == path:
                        trials[condition, arm, seed] = values
    with (original / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        compare_predictions(out, trials=trials, archived=list(csv.DictReader(stream)),
                            test_ids=dataset.ids[test], truth=dataset.targets[test])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset.zip")
    parser.add_argument("--original", type=Path, default=ROOT / "data/regression-results/archive-cnn/random")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-only", action="store_true", help="Score the frozen checkpoints in an existing output directory")
    args = parser.parse_args()
    dataset = load_dataset(args.data)
    split = make_split(dataset, "random")
    train, val, test = (split[key] for key in ("train", "validation", "test"))
    scale = float(np.median(dataset.images["clean"][train].max(axis=(1, 2))))
    previous = json.loads((args.original / "config.json").read_text(encoding="utf-8"))
    if previous["dataset_sha256"] != dataset.dataset_sha256 or previous["intensity_scale"] != scale:
        raise ValueError("Archive and preprocessing must match the original benchmark")
    inputs = {key: image / scale for key, image in dataset.images.items()}
    if args.score_only:
        saved = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
        if (saved["dataset_sha256"] != dataset.dataset_sha256 or saved["scale"] != scale
                or (args.original / "split.csv").read_bytes() != (args.out / "split.csv").read_bytes()):
            raise ValueError("Saved search must match the original archive, preprocessing, and split")
        score_saved(args.out, args.original, dataset, inputs, test, args.device)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    write_split(args.out / "split.csv", dataset, split)
    if (args.original / "split.csv").read_bytes() != (args.out / "split.csv").read_bytes():
        raise ValueError("Split manifest does not match the original benchmark")
    json_write(args.out / "config.json", dict(dataset_sha256=dataset.dataset_sha256, scale=scale, device=args.device,
                                             torch=str(torch.__version__), budgets=BUDGETS,
                                             screening_candidates=[asdict(candidate) for candidate in SCREEN],
                                             source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                            for p in (Path(__file__), Path(__file__).with_name("model.py"))}))
    log, epoch_log = [], []

    def run(stage, condition, candidate, seed):
        start = time.perf_counter()
        key = dict(stage=stage, condition=condition, seed=seed, **asdict(candidate))
        trial_dir = args.out / "trials"
        trial_dir.mkdir(exist_ok=True)
        path = trial_dir / f"{len(log):03}_{stage}_{condition}_{candidate.schedule}_{seed}.json"
        epochs, patience = BUDGETS[stage]
        model = fit("cnn", inputs[condition][train], dataset.targets[train], inputs[condition][val],
                    dataset.targets[val], seed=seed, device=args.device, epochs=epochs, patience=patience,
                    **asdict(candidate))
        best = model.history[model.best_epoch - 1]["validation_loss"]
        log.append(dict(**key, best_epoch=model.best_epoch, epochs_run=len(model.history),
                        validation_loss=best, seconds=time.perf_counter() - start, history=path.name))
        epoch_log.extend(dict(**key, **point) for point in best_by_budget(model.history))
        json_write(path, dict(**key, config=model.config, best_epoch=model.best_epoch, history=model.history))
        csv_write(args.out / "trials.csv", log)
        csv_write(args.out / "epoch_search.csv", epoch_log)
        print(f"{len(log):3} {stage:6} {condition:8} {candidate.schedule:11} "
              f"lr={candidate.learning_rate:g} wd={candidate.weight_decay:g} seed={seed} "
              f"epoch={model.best_epoch}/{len(model.history)} val={best:.6g}", flush=True)
        return model, best

    winners = {}
    for condition in CONDITIONS:
        screen_scores = {(condition, candidate): [run("screen", condition, candidate, 0)[1]] for candidate in SCREEN}
        promoted = validation_rank(condition, SCREEN, screen_scores)[:2]
        nearby = [replace(promoted[0], weight_decay=decay) for decay in (0.0, .001)]
        finalists = list(dict.fromkeys([CONTROL, *promoted, *nearby]))
        scores = {(condition, candidate): [run("refine", condition, candidate, seed)[1] for seed in (1, 2)]
                  for candidate in finalists}
        winners[condition] = validation_rank(condition, finalists, scores)[0]
    json_write(args.out / "selected.json", {condition: asdict(candidate) for condition, candidate in winners.items()})

    for condition, candidate in winners.items():
        for seed in range(3):
            for choice in dict.fromkeys((CONTROL, candidate)):
                model, _ = run("final", condition, choice, seed)
                which = [name for name, config in (("long_control", CONTROL), ("tuned", candidate)) if config == choice]
                torch.save(model.state_dict(), args.out / f"{condition}_{which[0]}_{seed}.pt")
    score_saved(args.out, args.original, dataset, inputs, test, args.device)


if __name__ == "__main__":
    main()
