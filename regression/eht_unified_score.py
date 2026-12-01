"""Compare the unified EHT estimator on fixed ID panels with paired bootstrap gains."""

import argparse
from pathlib import Path

import numpy as np

from .eht_rival_score import (
    REFERENCES, RESULTS, RIVALS, SEEDS, EXTERIOR_REFERENCES, PREDICTIONS, TARGETS,
    groups_for, load_panel, paired_gains, rows, score, write_csv,
)


SPLITS = ("random", "spin_gap", "inclination_gap", "central", "shifted")
ARMS = ("kernel", "taper", "unified")


def manifest_panel(root, split):
    gap = split.endswith("_gap")
    directory = root / ("archive-cnn" if gap else "eht-search-feature-study-v1") / split
    manifest = list(rows(directory / "split.csv"))
    test = [row for row in manifest if row["partition"] == "test"]
    ids = [int(row["id"]) for row in test]
    expected = 75 if gap else 94 if split == "random" else 476
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"{directory}: expected {expected} distinct test IDs")
    truth = np.array([[float(row["spin"]), float(row["inc_deg"])] for row in test])
    if gap:
        axis = "j_a" if split == "spin_gap" else "j_inc"
        levels = np.array([int(row[axis]) for row in test])
        masks = {"all": np.ones(len(ids), dtype=bool)}
        for level in sorted(set(levels)):
            masks[f"{axis}_{level}"] = levels == level
        if len(masks) != 4 or any(mask.sum() != 25 for mask in list(masks.values())[1:]):
            raise ValueError(f"{directory}: expected three held-out levels with 25 IDs each")
    else:
        masks = groups_for(split, manifest, test, truth)
        if split != "random":
            masks = {k: v for k, v in masks.items() if k == "outside_any" or k.startswith("far_both")}
    return ids, truth, masks


def compact_panel(path, expected, ids, truth):
    """Read deterministic predictions without requiring a seed column."""
    index = {sid: i for i, sid in enumerate(ids)}
    result = {name: np.full((1, len(ids), 2), np.nan) for name in expected}
    for row in rows(path):
        method, sid = row["method"], int(row["simulation_id"])
        if method not in result or sid not in index:
            raise ValueError(f"{path}: unexpected {method=} or {sid=}")
        i = index[sid]
        labels = [float(row[key]) for key in TARGETS]
        if not np.allclose(labels, truth[i], rtol=0, atol=1e-10):
            raise ValueError(f"{path}: truth mismatch for {sid}")
        if np.isfinite(result[method][0, i]).any():
            raise ValueError(f"{path}: duplicate {method=} and {sid=}")
        values = [float(row[key]) for key in PREDICTIONS]
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: invalid prediction for {sid}")
        result[method][0, i] = values
    if not all(np.isfinite(panel).all() for panel in result.values()):
        raise ValueError(f"{path}: missing predictions")
    return result


def archived_panels(root, split, ids, truth):
    feature_dir = root / "eht-search-feature-study-v1" / split
    cut = split != "random"
    searches = ["thin_plate", "neural_forward"] + (["neural_tangent"] if cut else [])
    methods = {f"{feat}_{search}": ("",) if search == "thin_plate" else SEEDS
               for feat in ("central24", "multiscale24", "kernel_projection") for search in searches}
    methods["kernel"] = ("",)
    archive = load_panel(feature_dir / "features_predictions.csv", methods, ids, truth)["full"]
    archive["historical_kernel"] = archive.pop("kernel")
    corrections = load_panel(feature_dir / "correction_predictions.csv",
                             {"kernel": ("",), "corrected": SEEDS, "full_search": SEEDS}, ids, truth)["full"]
    rival = load_panel(root / "eht-rival-final" / split / "predictions.csv",
                       {m: ("",) if m == "kernel" else SEEDS for m in RIVALS}, ids, truth)["full"]
    for panel in (corrections, rival):
        if not np.allclose(panel.pop("kernel"), archive["historical_kernel"], rtol=0, atol=1e-8):
            raise ValueError(f"{split}: historical kernel panels disagree")
        archive.update(panel)
    old_dir = root / "eht-extrapolation" / split if cut else root / "eht-forward-search"
    refs = REFERENCES + EXTERIOR_REFERENCES if cut else REFERENCES
    archive.update(load_panel(old_dir / "predictions.csv",
                              {m: ("",) if m.startswith("thin_plate") else SEEDS for m in refs},
                              ids, truth)["full"])
    return archive


def score_split(root, out, split):
    ids, truth, masks = manifest_panel(root, split)
    panel = compact_panel(out / split / "predictions.csv", ARMS, ids, truth)
    if split.endswith("_gap"):
        path = root / "eht-gap-forward" / split / "predictions.csv"
        reference = load_panel(path, {"thin_plate": ("",), "neural_forward": SEEDS}, ids, truth)["full"]
        if (out/split/"split.csv").read_bytes() != (path.parent/"split.csv").read_bytes():
            raise ValueError(f"{split}: model and forward search used different splits")
        cnn_path = root/"archive-cnn"/split/"predictions.csv"
        cnn = {(str(r["model_seed"]), int(r["simulation_id"])): r for r in rows(cnn_path)
               if r["method"] == "cnn" and r["train_on"] == r["test_on"] == "eht"}
        if len(cnn) != len(ids)*len(SEEDS):
            raise ValueError(f"{split}: incomplete CNN panel")
        estimates = []
        for seed in SEEDS:
            ordered = [cnn[seed, sid] for sid in ids]
            actual = np.array([[float(r[k]) for k in TARGETS] for r in ordered])
            np.testing.assert_allclose(actual, truth, rtol=0, atol=1e-10)
            estimates.append([[float(r[k]) for k in PREDICTIONS] for r in ordered])
        reference["cnn"] = np.array(estimates)
    else:
        reference = archived_panels(root, split, ids, truth)
    angular = compact_panel(out / split / "angular_predictions.csv", ("angular",), ids, truth)
    panel.update(angular)
    panel.update(reference)
    errors = {name: preds - truth for name, preds in panel.items()}
    comparisons = [(arm, baseline) for arm in (*ARMS, "angular") for baseline in reference]
    comparisons += [("angular", "unified"), ("angular", "kernel"), ("unified", "kernel"), ("unified", "taper"), ("taper", "kernel")]
    return (list(score(split, masks, errors, observation="full")),
            list(paired_gains(split, masks, errors, errors, comparisons)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=RESULTS / "eht-unified")
    args = parser.parse_args()
    panels = [score_split(args.reference_root, args.out, split) for split in SPLITS]
    for name, groups in zip(("scores", "pairs"), zip(*panels)):
        write_csv(args.out / f"{name}.csv", [row for group in groups for row in group])


if __name__ == "__main__":
    main()
