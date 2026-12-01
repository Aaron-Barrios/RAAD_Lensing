"""Train four downstream estimators from scratch on split-specific AE restorations."""
import json
from dataclasses import replace

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from . import eht_kerr as kerr, eht_unified as unified
from .catalog import candidate_grid
from .eht_hybrid_score import direct_family, references
from .eht_kerr_restoration import DATA, RESULTS, recover
from .eht_unified_score import ARMS, SPLITS, compact_panel, manifest_panel
from .extrapolation_models import fit_features, rbf_models
from .interpolation_search import indexed_search, select_index
from .model import fit

OUT = RESULTS / "eht-recovered-scratch"


def search(pixels, targets, tr, va, te, rectangle):
    templates, encode, _, _ = fit_features([pixels[tr]])
    low = targets[tr].min(0)
    span = np.ptp(targets[tr], axis=0)
    coords = (targets - low) / span
    if rectangle:
        grid, extended = candidate_grid(low, low + span)
    else:
        axis = np.linspace(0, 1, 401)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    candidates = ((dict(smoothing=s), model) for s, model in rbf_models(coords[tr], templates))
    best, _ = select_index(candidates, grid, encode(pixels[va]), coords[va], templates[0].std(0))
    index, _, weights, setting, model = best
    if rectangle:
        index = indexed_search(extended, model(extended)[:, 0, :], weights)
    estimates = index(encode(pixels[te])) * span + low
    return estimates, setting


def main():
    OUT.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    d = kerr.load_dataset(DATA / "dataset.zip")
    with np.load(RESULTS / "eht-kerr" / "operator_fine.npz") as f:
        operator = f["spin_angle"], f["inclination"], gaussian_filter(f["coefficients"], (.7, .7, 0, 0))
    summary = []
    for split in SPLITS:
        folder = RESULTS / "eht-kerr-calibrated" / split
        tr, va, held = kerr.read_split(d, folder)
        ids, truth, masks = manifest_panel(RESULTS, split)
        by_id = dict(zip(d.ids, range(len(d.ids))))
        te = np.array([by_id[i] for i in ids])
        assert set(te) == set(held) and not (set(tr) & set(te) or set(va) & set(te))
        np.testing.assert_allclose(truth, d.targets[te], rtol=0, atol=1e-12)
        rect = split in ("central", "shifted")
        mask = masks["far_both" if rect else "all"]
        direct = direct_family(split, ids, truth)
        raw = dict(cnn=direct["cnn" if split.endswith("_gap") else "archived_cnn"][:2],
                   search=references(RESULTS, split, ids, truth)["thin_plate"],
                   search_free=direct["unified"],
                   hybrid=compact_panel(folder / "predictions.csv", ("hybrid", "forward", "direct_mean"), ids, truth)["hybrid"])
        recovered = {name: [] for name in raw}
        for seed in (0, 1):
            dest = OUT / str(seed) / split
            dest.mkdir(parents=True, exist_ok=True)
            pred_file = dest / "predictions.csv"
            if not pred_file.exists():
                images = recover(d, split, folder, device, seed)
                print(split, seed, "selecting Kerr configurations", flush=True)
                kfolder = dest / "kerr" / split
                if not (kfolder / "config.json").exists():
                    kerr.train(operator, kerr.coeffs(images), d, split, dest / "kerr")
                predictions = {"hybrid": kerr.predict(images[te], kfolder)}
                ufolder = dest / "unified"
                if not (ufolder / "predictions.csv").exists():
                    unified.run(replace(d, images={"eht": images}), split, RESULTS, ufolder)
                predictions["search_free"] = compact_panel(ufolder / "predictions.csv", ARMS, ids, truth)["unified"][0]
                scale = float(np.median(d.images["clean"][tr].max(axis=(1, 2))))
                scaled = images / scale
                predictions["search"], settings = search(scaled, d.targets, tr, va, te, rect)
                epochs, patience = (150, 20) if split.endswith("_gap") else (450, 145)
                print(split, seed, "training CNN", flush=True)
                cnn = fit("cnn", scaled[tr], d.targets[tr], scaled[va], d.targets[va],
                          seed=seed, device=device, epochs=epochs, patience=patience)
                estimates = cnn.predict(scaled[te])
                predictions["cnn"] = estimates.clip(0, [1, 90]) if rect else estimates
                torch.save(cnn.state_dict(), dest / "cnn.pt")
                (dest / "settings.json").write_text(json.dumps(dict(search=settings, cnn_epoch=cnn.best_epoch, scale=scale)))
                kerr.write_csv(pred_file, [dict(method=name, simulation_id=sid, spin=y[0], inclination_deg=y[1],
                                                spin_pred=p[0], inclination_pred_deg=p[1])
                                           for name, arr in predictions.items()
                                           for sid, y, p in zip(ids, truth, arr, strict=True)])
            panel = compact_panel(pred_file, raw, ids, truth)
            for name in raw:
                recovered[name].append(panel[name][0])
        draws = np.random.default_rng(2381).integers(mask.sum(), size=(10000, mask.sum()))
        for name in raw:
            blur_loss = abs(raw[name] - truth).mean(0)[mask]
            ae_loss = abs(np.asarray(recovered[name]) - truth).mean(0)[mask]
            delta = ae_loss - blur_loss
            for j, target in enumerate(("spin", "inclination_deg")):
                lo, hi = np.percentile(delta[draws, j].mean(1), [2.5, 97.5])
                summary.append(dict(split=split, n=mask.sum(), method=name, target=target, blurred=blur_loss[:, j].mean(),
                                    recovered=ae_loss[:, j].mean(), delta=delta[:, j].mean(), lo95=lo, hi95=hi))
        kerr.write_csv(OUT / "summary.csv", summary)


if __name__ == "__main__":
    main()
