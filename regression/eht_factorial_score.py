"""Score the frozen four-arm EHT factorial against archived search references."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .eht_final_score import DRAW_COUNT, DRAW_SEED, raw_index, references, summarize_contrast
from .eht_rival_score import RESULTS, TARGETS, rows, write_csv
from .eht_unified_score import SPLITS, compact_panel, manifest_panel


ARMS = ("control", "ring", "neighbor", "combined")
PRIMARY = "combined"
GRID_COLUMNS = ("j_a", "j_inc")
PARITY_ATOL = np.array([1e-9, 1e-7])


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_manifest(path, labels):
    result = {}
    for row in rows(path):
        sid = int(row["id"])
        grid = tuple(int(row[key]) for key in GRID_COLUMNS)
        truth = float(row["spin"]), float(row["inc_deg"])
        if (sid in result or sid not in labels or truth != labels[sid] or
                not all(0 <= level < 25 for level in grid) or 25*grid[0]+grid[1] != sid):
            raise ValueError(f"{path}: inconsistent simulation {sid}")
        partition = row["partition"]
        if partition not in ("train", "validation", "test", "buffer"):
            raise ValueError(f"{path}: unexpected partition {partition!r}")
        result[sid] = partition, grid
    if set(result) != set(labels):
        raise ValueError(f"{path}: manifest does not cover the archive")
    return result


def adjacent_edges(grid, truth, mask, axis):
    """Positive physical direction, a single grid step, both endpoints inside scope."""
    by_cell = {tuple(grid[i]): i for i in np.flatnonzero(mask)}
    edges = []
    for cell, index in by_cell.items():
        neighbor = list(cell)
        neighbor[axis] += 1
        if tuple(neighbor) in by_cell:
            other = by_cell[tuple(neighbor)]
            edges.append((index, other) if truth[index, axis] < truth[other, axis] else (other, index))
    return np.array(edges, dtype=int).reshape(-1, 2)


def directional_diagnostics(split, group, axis, edges, truth, depth, predictions):
    left, right = edges.T
    spacing = (truth[right, axis] - truth[left, axis])[:, None]
    if np.any(spacing <= 0):
        raise ValueError("Expected strictly increasing physical edge targets")
    max_depth = np.maximum(depth[left], depth[right])
    periods = (
        ("all_depths", np.ones(len(edges), dtype=bool)),
        ("inside_train_box", (max_depth == 0).all(axis=1)),
        ("outer_one_axis", (max_depth > 0).sum(axis=1) == 1),
        ("outer_both_axes", (max_depth > 0).all(axis=1)),
        ("max_depth_1_to_2", (max_depth.max(axis=1) >= 1) & (max_depth.max(axis=1) <= 2)),
        ("max_depth_3_to_4", (max_depth.max(axis=1) >= 3) & (max_depth.max(axis=1) <= 4)),
        ("max_depth_5_plus", max_depth.max(axis=1) >= 5),
    )
    off = 1-axis
    for method, prediction in predictions.items():
        if len(prediction) != 1:
            raise ValueError(f"Edge diagnostics require deterministic arm predictions: {method}")
        change = prediction[0, right] - prediction[0, left]
        slope = change/spacing
        for period, include in periods:
            sin = slope[include, axis]
            cout = slope[include, off]
            yield dict(split=split, group=group, axis=TARGETS[axis], cross_axis=TARGETS[off],
                       method=method, support_depth=period, n_edges=len(sin),
                       n_ids=len(np.unique(edges[include])),
                       reversals=int((sin < 0).sum()), flat=int((sin == 0).sum()),
                       mean_signed_slope=float(sin.mean()) if len(sin) else "",
                       mean_signed_slope_error=float((sin-1).mean()) if len(sin) else "",
                       mean_absolute_slope_error=float(np.abs(sin-1).mean()) if len(sin) else "",
                       mean_signed_cross_slope=float(cout.mean()) if len(cout) else "",
                       mean_absolute_cross_slope=float(np.abs(cout).mean()) if len(cout) else "")


def shifted_turnover(ids, grid, truth, primary_mask, predictions):
    """Retrospective same-spin 82.39-to-89.43 comparisons and 8.11 saturation."""
    far = np.flatnonzero(primary_mask)
    for spin_level in np.unique(grid[far, 0]):
        test_ids = {grid[i, 1]: i for i in far if grid[i, 0] == spin_level}
        if not {0, 3, 24} <= test_ids.keys():
            raise ValueError(f"Shifted far-both diagnostic lacks endpoints for spin level {spin_level}")
        high, mid, low = (test_ids[level] for level in (0, 3, 24))
        for name, pred in predictions.items():
            upper = pred[0, high, 1]
            middle = pred[0, mid, 1]
            lower = pred[0, low, 1]
            yield dict(arm=name, spin=float(truth[high, 0]), high_id=ids[high], mid_id=ids[mid],
                       low_id=ids[low], high_truth=truth[high, 1], mid_truth=truth[mid, 1],
                       low_truth=truth[low, 1], high_pred=upper, mid_pred=middle,
                       low_pred=lower, high_minus_mid=upper-middle,
                       true_high_minus_mid=truth[high, 1]-truth[mid, 1],
                       high_reversal=bool(upper < middle), low_within_0_002=bool(abs(lower) <= .002))


def evaluate(reference_root, output):
    archive = reference_root.parent / "dataset.zip"
    labels = raw_index(archive)
    archive_digest = digest(archive)
    frozen_root = reference_root / "eht-final"
    searches, paired, directional, turnover, parity, id_errors = [], [], [], [], [], []
    provenance = {}
    for split in SPLITS:
        ids, truth, masks = manifest_panel(reference_root, split)
        frozen = frozen_root / split
        frozen_digest = json.loads((frozen / "config.json").read_text())["archive_sha256"]
        if archive_digest != frozen_digest:
            raise ValueError(f"{split}: frozen archive digest mismatch")
        original = load_manifest(frozen / "split.csv", labels)
        if set(ids) != {sid for sid, (role, _) in original.items() if role == "test"}:
            raise ValueError(f"{split}: primary scoring manifest differs from frozen candidate manifest")
        np.testing.assert_allclose(truth, [labels[sid] for sid in ids], atol=1e-12, rtol=0)
        grid = np.array([original[sid][1] for sid in ids])
        train_grid = np.array([cell for role, cell in original.values() if role == "train"])
        depth = np.maximum(np.maximum(train_grid.min(axis=0) - grid, grid - train_grid.max(axis=0)), 0)
        predictions, inputs = {}, {}
        for arm in ARMS:
            directory = output / arm / split
            manifest = directory / "split.csv"
            source = directory / "predictions.csv"
            if load_manifest(manifest, labels) != original:
                raise ValueError(f"{manifest}: partitions or grid differ from frozen split")
            prediction = compact_panel(source, ("direct",), ids, truth)["direct"]
            if np.any(prediction < 0) or np.any(prediction > np.array([1., 90.])):
                raise ValueError(f"{source}: physically out-of-range prediction")
            predictions[arm] = prediction
            inputs[arm] = dict(prediction_sha256=digest(source), manifest_sha256=digest(manifest))
        historical = compact_panel(frozen / "predictions.csv", ("direct",), ids, truth)["direct"]
        references_by_name = references(reference_root, split, ids, truth)
        group = "far_both" if split in ("central", "shifted") else "all"
        primary_mask = masks[group]
        size = int(primary_mask.sum())
        draws = np.random.default_rng(DRAW_SEED).integers(size, size=(DRAW_COUNT, size))
        counts = np.stack([np.bincount(draw, minlength=size) for draw in draws])
        provenance[split] = dict(test_ids=len(ids), primary_ids=size, primary_group=group,
                                 eligible_searches={name: len(data) for name, data in references_by_name.items()},
                                 inputs=inputs)

        for axis, target in enumerate(TARGETS):
            for scope, mask in (("all_test", np.ones(len(ids), dtype=bool)), ("primary", primary_mask)):
                delta = abs(predictions["control"][0, mask, axis]-historical[0, mask, axis])
                parity.append(dict(split=split, scope=scope, target=target, n_ids=len(delta),
                                   max_absolute_difference=float(delta.max()),
                                   mean_absolute_difference=float(delta.mean()),
                                   atol=float(PARITY_ATOL[axis]),
                                   within_tolerance=bool(delta.max() <= PARITY_ATOL[axis])))
            arm_losses = {name: abs(pred[:, primary_mask, axis]-truth[primary_mask, axis]).mean(axis=0)
                          for name, pred in predictions.items()}
            reference_losses = {name: abs(pred[:, primary_mask, axis]-truth[primary_mask, axis]).mean(axis=0)
                                for name, pred in references_by_name.items()}
            for method, losses in (arm_losses | reference_losses).items():
                for sid, loss in zip(np.asarray(ids)[primary_mask], losses, strict=True):
                    id_errors.append(dict(split=split, group=group, target=target, simulation_id=int(sid),
                                          method=method, mean_absolute_error=float(loss)))
            for arm, loss in arm_losses.items():
                comparison = summarize_contrast(split, group, target, "full_or_hybrid",
                                                sorted(reference_losses),
                                                reference_losses | {"direct": loss}, draws, counts)
                searches.append(dict(arm=arm, confirmatory=(arm == PRIMARY), **comparison))
            for baseline, candidate in combinations(ARMS, 2):
                contrast = summarize_contrast(split, group, target, "paired_arms", [baseline],
                                              {baseline: arm_losses[baseline], "direct": arm_losses[candidate]},
                                              draws, None)
                paired.append(dict(baseline=baseline, candidate=candidate, **contrast))

        scopes = {"primary": primary_mask}
        if not primary_mask.all():
            scopes["all_test"] = np.ones(len(ids), dtype=bool)
        for scope, mask in scopes.items():
            for axis in range(len(TARGETS)):
                edges = adjacent_edges(grid, truth, mask, axis)
                directional.extend(directional_diagnostics(split, scope, axis, edges, truth, depth,
                                                           predictions | {"frozen_direct": historical}))
        if split == "shifted":
            turnover.extend(shifted_turnover(ids, grid, truth, primary_mask,
                                             predictions | {"frozen_direct": historical}))

    primary = [row for row in searches if row["confirmatory"]]
    if len(primary) != len(SPLITS)*len(TARGETS):
        raise ValueError("Missing confirmatory comparisons")
    summary = dict(combined=PRIMARY, archive_sha256=archive_digest, draws=DRAW_COUNT, rng_seed=DRAW_SEED,
                   error_order="absolute error per seed, then mean within ID; bootstrap equal-weight test IDs",
                   comparator_rule="minimum panel-wide errors by whole method for each paired draw and target",
                   archive_context="retrospective reuse of known panels",
                   all_pass=all(row["lower_above_zero"] for row in primary),
                   control_parity=all(row["within_tolerance"] for row in parity),
                   supported_endpoints=sum(row["lower_above_zero"] for row in primary),
                   total_endpoints=len(primary), primary=primary, inputs=provenance)
    for name, records in (("comparisons.csv", searches), ("arm_contrasts.csv", paired),
                          ("directional_diagnostics.csv", directional), ("shifted_turnover.csv", turnover),
                          ("control_parity.csv", parity), ("id_errors.csv", id_errors)):
        write_csv(output / name, records)
    (output / "verification.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=RESULTS / "eht-factorial")
    args = parser.parse_args()
    result = evaluate(args.reference_root, args.out)
    for row in result["primary"]:
        print(row["split"], row["target"], row["winner"], row["candidate_mae"], row["gain"],
              row["lo95"], row["hi95"])
    print(f"{result['supported_endpoints']}/{result['total_endpoints']} supported endpoints")
    print(f"Frozen control parity: {result['control_parity']}")


if __name__ == "__main__":
    main()
