"""Score a frozen direct candidate against archived searches on paired EHT test IDs."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .eht_rival_score import SEEDS, TARGETS, load_panel, score, write_csv
from .eht_unified_score import ARMS, RESULTS, SPLITS, archived_panels, compact_panel, manifest_panel


DRAW_COUNT = 3000
DRAW_SEED = 20261127
GAP_MODELS = {"thin_plate": ("",), "neural_forward": SEEDS}


def raw_index(path):
    with ZipFile(path) as archive:
        (name,) = [p for p in archive.namelist() if p.endswith("clean_imgs/index.csv")]
        source = csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig")))
        index = {int(row["id"]): (float(row["spin"]), float(row["inc_deg"])) for row in source}
    if len(index) != 625:
        raise ValueError(f"{path}: incomplete archive index")
    return index


def references(root, split, ids, truth):
    if split.endswith("_gap"):
        path = root / "eht-gap-forward" / split / "predictions.csv"
        return load_panel(path, GAP_MODELS, ids, truth)["full"]
    archive = archived_panels(root, split, ids, truth)
    families = ["thin_plate", "neural_forward"]
    names = ["full_search", "corrected"]
    if split != "random":
        families.append("neural_tangent")
        names.extend(["thin_plate_bounded", "neural_forward_bounded"])
    for family in families:
        names.append(family)
        for feature in ("central24", "kernel_projection", "multiscale24"):
            names.append(f"{feature}_{family}")
    return {name: archive[name] for name in sorted(names)}


def summarize_contrast(split, group, target, kind, names, losses, draws, counts):
    """Each column is one test ID; a bootstrap draw chooses a whole method for that panel."""
    candidate = losses["direct"]
    differences = np.stack([losses[name] - candidate for name in names])
    observed = differences.mean(axis=1)
    winner = int(observed.argmin())
    # Form empirical distributions by resampling paired IDs, then reselecting the
    # lowest panel-wide seed-mean absolute error for every draw.
    boot = np.stack([delta[draws].mean(axis=1) for delta in differences])
    selected = boot.min(axis=0)
    low, high = np.percentile(selected, [2.5, 97.5])
    fixed_low, fixed_high = np.percentile(boot[winner], [2.5, 97.5])
    if counts is not None:
        # Independent arithmetic on the raw errors for primary comparisons:
        # weighted comparator MAE minus weighted candidate MAE, without paired deltas.
        comparator = np.stack([losses[name] for name in names])
        raw_gain = ((comparator @ counts.T).min(axis=0) - candidate @ counts.T) / len(candidate)
        np.testing.assert_allclose(selected, raw_gain, atol=3e-12, rtol=1e-12)
    wins = Counter(names[k] for k in boot.argmin(axis=0))
    return dict(split=split, group=group, target=target, comparison=kind, winner=names[winner],
                n_ids=len(candidate), candidate_mae=candidate.mean(), reference_mae=losses[names[winner]].mean(),
                gain=observed[winner], lo95=low, hi95=high, fixed_winner_lo95=fixed_low,
                fixed_winner_hi95=fixed_high, lower_above_zero=bool(low > 0),
                candidate_better_ids=int((differences[winner] > 0).sum()),
                candidate_worse_ids=int((differences[winner] < 0).sum()),
                bootstrap_winner_counts=json.dumps(wins, sort_keys=True))


def evaluate(root, out, repeat_gap=None):
    archive_file = root.parent / "dataset.zip"
    archive_labels = raw_index(archive_file)
    with archive_file.open("rb") as source:
        archive_sha = hashlib.file_digest(source, "sha256").hexdigest()
    scores, comparisons, id_errors, primary, provenance, repeat = [], [], [], [], {}, []
    for split in SPLITS:
        ids, truth, masks = manifest_panel(root, split)
        np.testing.assert_allclose(truth, [archive_labels[sid] for sid in ids], rtol=0, atol=1e-12)
        raw_file = out / split / "predictions.csv"
        deploy = compact_panel(raw_file, ("direct",), ids, truth)
        previous = compact_panel(root / "eht-unified" / split / "predictions.csv", ARMS, ids, truth)
        search = references(root, split, ids, truth)
        predictions = {**deploy, **search, "unified": previous["unified"], "kernel": previous["kernel"]}
        signed = {name: values - truth for name, values in predictions.items()}
        scores.extend(score(split, masks, signed, observation="full"))
        endpoint = "far_both" if split in ("central", "shifted") else "all"
        provenance[split] = dict(test_ids=len(ids), primary_ids=int(masks[endpoint].sum()),
                                 prediction_sha256=hashlib.sha256(raw_file.read_bytes()).hexdigest(),
                                 eligible_searches=sorted(search))
        alternates = None
        if repeat_gap and split == "inclination_gap":
            alternates = load_panel(repeat_gap / split / "predictions.csv", GAP_MODELS, ids, truth)["full"]
        for group, mask in masks.items():
            size = int(mask.sum())
            draws = np.random.default_rng(DRAW_SEED).integers(size, size=(DRAW_COUNT, size))
            is_primary = group == endpoint
            counts = np.stack([np.bincount(row, minlength=size) for row in draws]) if is_primary else None
            for axis, target in enumerate(TARGETS):
                losses = {name: np.abs(error[:, mask, axis]).mean(axis=0) for name, error in signed.items()}
                sets = {"full_or_hybrid": sorted(search), "full_only": sorted(set(search) - {"corrected"}),
                        "previous_unified": ["unified"], "original_kernel": ["kernel"]}
                for kind, names in sets.items():
                    item = summarize_contrast(split, group, target, kind, names, losses, draws, counts)
                    comparisons.append(item)
                    if is_primary and kind == "full_or_hybrid":
                        primary.append(item)
                if not is_primary:
                    continue
                if alternates is not None:
                    adjusted = dict(losses)
                    for name, values in alternates.items():
                        adjusted[name] = np.abs(values[:, mask, axis] - truth[mask, axis]).mean(axis=0)
                    item = summarize_contrast(split, group, target, "fresh_gap_sensitivity", sorted(alternates),
                                              adjusted, draws, counts)
                    repeat.append(item)
                for name, loss in losses.items():
                    for sid, error in zip(np.asarray(ids)[mask], loss, strict=True):
                        id_errors.append(dict(split=split, group=group, simulation_id=int(sid), target=target,
                                              method=name, mean_absolute_error=error))
    verified = dict(archive_sha256=archive_sha, id_bootstrap_draws=DRAW_COUNT, rng_seed=DRAW_SEED,
                    error_order="absolute error per seed, then mean within ID; draw IDs with replacement",
                    comparator_rule="lowest mean held-out error among eligible methods, reselected per draw and target",
                    primary_raw_arithmetic="checked every paired draw against separate count-weighted raw losses",
                    inputs=provenance, supported_endpoints=sum(item["lower_above_zero"] for item in primary),
                    total_endpoints=len(primary), all_pass=all(item["lower_above_zero"] for item in primary),
                    primary=primary, optional_refitted_gap=repeat)
    write_csv(out / "scores.csv", scores)
    write_csv(out / "comparisons.csv", comparisons)
    write_csv(out / "verification_id_errors.csv", id_errors)
    (out / "verification.json").write_text(json.dumps(verified, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=RESULTS/"eht-final")
    parser.add_argument("--repeat-gap", type=Path, help="Optional directory containing a refitted inclination gap.")
    args = parser.parse_args()
    result = evaluate(args.reference_root, args.out, args.repeat_gap)
    for row in result["primary"]:
        print(row["split"], row["target"], row["winner"], row["candidate_mae"], row["gain"], row["lo95"], row["hi95"])
    print(f"{result['supported_endpoints']}/{result['total_endpoints']} supported endpoints")


if __name__ == "__main__":
    main()
