"""Score EHT rival predictions against the frozen archive and exterior references.

Scores average seed-level statistics. Gains are reference MAE minus candidate
MAE, so a positive corner-mask gain favors the masked observation.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "data" / "regression-results"
SEEDS = ("0", "1", "2")
RIVALS = ("chart", "tied", "direct", "kernel")
REFERENCES = ("cnn", "thin_plate", "neural_forward")
EXTERIOR_REFERENCES = ("neural_tangent", "thin_plate_bounded", "neural_forward_bounded")
TARGETS = ("spin", "inclination_deg")
PREDICTIONS = ("spin_pred", "inclination_pred_deg")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def load_panel(path, expected, ids, truth, *, masked=False):
    """Return method arrays indexed by seed, manifest ID, and target."""
    id_index = {identifier: index for index, identifier in enumerate(ids)}
    columns = {"full": PREDICTIONS}
    if masked:
        columns["masked"] = tuple(f"masked_{name}" for name in PREDICTIONS)
    values = {kind: {name: np.full((len(seeds), len(ids), 2), np.nan)
                     for name, seeds in expected.items()} for kind in columns}
    seen = set()
    for row in rows(path):
        method, seed = row["method"], row["seed"]
        if method == "kernel" and seed == "0":
            seed = ""
        identifier = int(row["simulation_id"])
        key = method, seed, identifier
        if method not in expected or seed not in expected[method] or identifier not in id_index:
            raise ValueError(f"{path}: unexpected method, seed, or ID {key}")
        if key in seen:
            raise ValueError(f"{path}: duplicate prediction {key}")
        seen.add(key)
        seed_index = expected[method].index(seed)
        index = id_index[identifier]
        observed_truth = [float(row[target]) for target in TARGETS]
        if not np.allclose(observed_truth, truth[index], rtol=0, atol=1e-10):
            raise ValueError(f"{path}: ground truth differs from split for ID {identifier}")
        for kind, names in columns.items():
            pair = np.array([float(row[name]) for name in names])
            if not np.isfinite(pair).all():
                raise ValueError(f"{path}: non-finite {kind} prediction {key}")
            values[kind][method][seed_index, index] = pair
    count = len(ids) * sum(map(len, expected.values()))
    if len(seen) != count:
        raise ValueError(f"{path}: expected {count} predictions, found {len(seen)}")
    return values


def groups_for(split, manifest, test, truth):
    masks = {"all": np.ones(len(test), dtype=bool)}
    if split == "random":
        return masks
    train = [row for row in manifest if row["partition"] == "train"]
    train_grid = np.array([[int(row["j_a"]), int(row["j_inc"])] for row in train])
    train_truth = np.array([[float(row["spin"]), float(row["inc_deg"])] for row in train])
    test_grid = np.array([[int(row["j_a"]), int(row["j_inc"])] for row in test])
    distance = np.maximum(np.maximum(train_grid.min(axis=0) - test_grid,
                                    test_grid - train_grid.max(axis=0)), 0)
    outside = distance > 0
    near = outside & (distance < 3)
    far = distance >= 3
    both = outside.all(axis=1)
    masks.update(
        in_range=~outside.any(axis=1),
        outside_any=outside.any(axis=1),
        near_spin=near[:, 0] & ~outside[:, 1],
        far_spin=far[:, 0] & ~outside[:, 1],
        near_inclination=near[:, 1] & ~outside[:, 0],
        far_inclination=far[:, 1] & ~outside[:, 0],
        near_both=near.all(axis=1),
        mixed_both=both & near.any(axis=1) & far.any(axis=1),
        far_both=far.all(axis=1),
    )
    for spin_side, spin_mask in (("low", truth[:, 0] < train_truth[:, 0].min()),
                                 ("high", truth[:, 0] > train_truth[:, 0].max())):
        for inc_side, inc_mask in (("low", truth[:, 1] < train_truth[:, 1].min()),
                                   ("high", truth[:, 1] > train_truth[:, 1].max())):
            masks[f"far_both_{spin_side}_{inc_side}"] = masks["far_both"] & spin_mask & inc_mask
    return masks


def score(split, masks, errors, *, observation):
    for group, mask in masks.items():
        for method, signed in errors.items():
            subset = signed[:, mask]
            absolute = np.abs(subset)
            mae = absolute.mean(axis=1)
            bias = subset.mean(axis=1)
            p90 = np.percentile(absolute, 90, axis=1)
            for axis, target in enumerate(TARGETS):
                yield dict(split=split, group=group, observation=observation, method=method,
                           target=target, n_ids=int(mask.sum()), n_seeds=len(mae),
                           mae=mae[:, axis].mean(), seed_mae_min=mae[:, axis].min(),
                           seed_mae_max=mae[:, axis].max(), bias=bias[:, axis].mean(),
                           p90_abs_error=p90[:, axis].mean())


def paired_gains(split, masks, errors, references, pairs):
    """Bootstrap ID-level gains with fitted seeds held fixed."""
    for group, mask in masks.items():
        size = int(mask.sum())
        draws = np.random.default_rng(20261127).integers(size, size=(3000, size))
        for method, reference in pairs:
            delta = np.abs(references[reference][:, mask]) - np.abs(errors[method][:, mask])
            per_id = delta.mean(axis=0)
            low, high = np.percentile(per_id[draws].mean(axis=1), [2.5, 97.5], axis=0)
            seed_gain = delta.mean(axis=1)
            for axis, target in enumerate(TARGETS):
                yield dict(split=split, group=group, method=method, reference=reference, target=target,
                           n_ids=size, gain=per_id[:, axis].mean(), lo95=low[axis], hi95=high[axis],
                           seed_gain_min=seed_gain[:, axis].min(), seed_gain_max=seed_gain[:, axis].max())


def score_split(split, out, reference_root):
    if split == "random":
        ref = reference_root / "eht-forward-search"
        reference_names = REFERENCES
    else:
        ref = reference_root / "eht-extrapolation" / split
        reference_names = REFERENCES + EXTERIOR_REFERENCES
    manifest = list(rows(ref / "split.csv"))
    test = [row for row in manifest if row["partition"] == "test"]
    ids = [int(row["id"]) for row in test]
    expected_size = 94 if split == "random" else 476
    if len(ids) != expected_size or len(set(ids)) != expected_size:
        raise ValueError(f"{ref}: expected {expected_size} distinct test IDs")
    truth = np.array([[float(row["spin"]), float(row["inc_deg"])] for row in test])
    masks = groups_for(split, manifest, test, truth)
    old_seeds = {name: ("",) if name.startswith("thin_plate") else SEEDS for name in reference_names}
    new_seeds = {name: ("",) if name == "kernel" else SEEDS for name in RIVALS}
    original = load_panel(ref / "predictions.csv", old_seeds, ids, truth)["full"]
    rival = load_panel(out / split / "predictions.csv", new_seeds, ids, truth, masked=True)
    full = {method: pred - truth for method, pred in {**original, **rival["full"]}.items()}
    masked = {method: pred - truth for method, pred in rival["masked"].items()}
    comparisons = [(method, reference) for method in RIVALS for reference in reference_names]
    comparisons.extend(("chart", control) for control in RIVALS if control != "chart")
    per_seed = []
    for group, mask in masks.items():
        for method, panel in full.items():
            for seed, signed in enumerate(panel):
                for axis, target in enumerate(TARGETS):
                    per_seed.append(dict(split=split, group=group, method=method, target=target,
                                         seed=seed if len(panel) > 1 else "", n_ids=int(mask.sum()),
                                         mae=np.abs(signed[mask, axis]).mean()))
    return (
        [*score(split, masks, full, observation="full"), *score(split, masks, masked, observation="masked")],
        list(paired_gains(split, masks, full, full, comparisons)),
        list(paired_gains(split, masks, masked, full, [(method, method) for method in RIVALS])),
        per_seed,
    )


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "eht-rival-final")
    parser.add_argument("--reference-root", type=Path, default=RESULTS)
    parser.add_argument("--splits", choices=("random", "central", "shifted"), nargs="+",
                        default=("random", "central", "shifted"))
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Split names must be distinct.")
    results = [score_split(split, args.out, args.reference_root) for split in args.splits]
    for name, batches in zip(("scores.csv", "paired_gains.csv", "corner_mask_gains.csv", "per_seed.csv"), zip(*results)):
        write_csv(args.out / name, [row for batch in batches for row in batch])


if __name__ == "__main__":
    main()
