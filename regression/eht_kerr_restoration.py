"""Paired EHT-image substitution and fixed-configuration Kerr recalibration study."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from . import eht_kerr as kerr
from .autoencoder import evaluate, fit, make_model
from .autoencoder_run import CONTROLLED, VALIDATION, controlled_images, observation
from .eht_hybrid_score import direct_family, references
from .eht_unified_score import SPLITS, compact_panel, manifest_panel

RESULTS = kerr.RESULTS
DATA = RESULTS.parent
OUT = RESULTS / "eht-kerr-restoration"


def recover(d, split, folder, device, seed):
    tr, va, _ = kerr.read_split(d, folder)
    scale = float(np.median(d.images["clean"][tr].max(axis=(1, 2))))
    model = make_model("restore", seed, device)
    original = DATA / "autoencoder-results" / split
    if original.exists():
        for a, b in zip(kerr.read_split(d, original), kerr.read_split(d, folder), strict=True):
            np.testing.assert_array_equal(np.sort(a), np.sort(b))
        cfg = json.loads((original / "config.json").read_text())
        assert cfg["archive_sha256"] == d.archive_sha256 and cfg["scale"] == scale
        checkpoint = torch.load(original / f"restore_{seed}.pt", map_location=device)
        model.load_state_dict(checkpoint["model_state"])
    else:
        # Reproduce the restoration-only training protocol on the rectangle's own IDs.
        blurred, peak = controlled_images(d, tr)

        def partition(specs, ids):
            x = np.stack([observation(d, blurred, peak, case, draw, ids) for case, draw in specs])
            return torch.as_tensor(x[:, :, None] / scale, device=device), torch.as_tensor(ids, device=device), None

        train = partition([(case, draw) for draw in range(2) for case in CONTROLLED], tr)
        valid = partition([(case, 2) for case in VALIDATION], va)
        clean = torch.as_tensor(d.images["clean"][:, None] / scale, device=device)
        fit(model, train, valid, d.targets, clean, seed=seed, epochs=60, patience=15, reconstruction_weight=1.)
    eht = torch.as_tensor(d.images["eht"][None, :, None] / scale, device=device)
    _, restored = evaluate(model, eht)
    return restored[0, :, 0].cpu().numpy() * scale


def recalibrate(operator, recovered, tr, te, targets, folder):
    config = (folder / "config.json").read_text()
    choices = json.loads(config)["choices"]
    keys = {tuple(key) for pair in choices.values() for axis in pair for key in axis}
    x = kerr.coeffs(recovered[tr])
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        (dest / "config.json").write_text(config)
        for dim in sorted({key[0] for key in keys}):
            ctx = kerr.setup(operator, x, targets[tr], dim)
            for key in sorted(keys):
                if key[0] == dim:
                    np.savez(dest / kerr.filename(key), **kerr.fit(ctx, *key[1:]))
        return kerr.predict(recovered[te], dest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    d = kerr.load_dataset(DATA / "dataset.zip")
    row_by_id = {sid: i for i, sid in enumerate(d.ids)}
    with np.load(RESULTS / "eht-kerr" / "operator_fine.npz") as f:
        operator = f["spin_angle"], f["inclination"], gaussian_filter(f["coefficients"], (.7, .7, 0, 0))
    summary, predictions = [], []
    for split in SPLITS:
        print(split, flush=True)
        folder = RESULTS / "eht-kerr-calibrated" / split
        ids, truth, masks = manifest_panel(RESULTS, split)
        tr, _, held_out = kerr.read_split(d, folder)
        te = np.array([row_by_id[sid] for sid in ids])
        np.testing.assert_array_equal(np.sort(held_out), np.sort(te))
        np.testing.assert_allclose(d.targets[te], truth, atol=1e-12, rtol=0)
        raw = kerr.predict(d.images["eht"][te], folder)
        archived = compact_panel(folder / "predictions.csv", ("hybrid", "forward", "direct_mean"), ids, truth)
        np.testing.assert_allclose(raw, archived["hybrid"][0], atol=1e-7, rtol=0)
        direct = direct_family(split, ids, truth)
        search = references(RESULTS, split, ids, truth)
        panels = {"raw_hybrid": [raw], "restored_frozen": [], "restored_refit": [],
                  "search_free_kernel": direct["kernel"], "search_thin_plate": search["thin_plate"],
                  "original_cnn": direct["cnn" if split.endswith("_gap") else "archived_cnn"]}
        for seed in (0, 1):
            recovered = recover(d, split, folder, device, seed)
            panels["restored_frozen"].append(kerr.predict(recovered[te], folder))
            panels["restored_refit"].append(recalibrate(operator, recovered, tr, te, d.targets, folder))
        mask = masks["far_both" if split in ("central", "shifted") else "all"]
        draws = np.random.default_rng(2381).integers(mask.sum(), size=(10000, mask.sum()))
        for name, panel in panels.items():
            for seed, arr in enumerate(panel):
                for sid, y, p in zip(ids, truth, arr, strict=True):
                    predictions.append(dict(split=split, method=name, replicate=seed, id=sid, spin=y[0],
                                       inclination_deg=y[1], spin_pred=p[0], inclination_pred_deg=p[1]))
            errors = abs(np.asarray(panel) - truth).mean(0)[mask]
            delta = errors - abs(raw - truth)[mask]
            for axis, target in enumerate(("spin", "inclination_deg")):
                lo, hi = np.percentile(delta[draws, axis].mean(1), [2.5, 97.5])
                summary.append(dict(split=split, n=mask.sum(), method=name, target=target, mae=errors[:, axis].mean(),
                                    excess_vs_raw=delta[:, axis].mean(), lo95=lo, hi95=hi))
        kerr.write_csv(OUT / "predictions.csv", predictions)
        kerr.write_csv(OUT / "summary.csv", summary)


if __name__ == "__main__":
    main()
