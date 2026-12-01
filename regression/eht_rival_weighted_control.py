"""Post-review diagnostic for independent slopes under the chart's training weights."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_dataset
from .eht_rival import Encoder, chart_predict, read_split
from .model import _deterministic_algorithms
from .report import csv_write
from .run import ROOT


def run(root):
    dataset = load_dataset(ROOT / "data/dataset.zip")
    summary = []
    for split in ("random", "central", "shifted"):
        path = root / split
        config = json.loads((path / "config.json").read_text())
        ref = Path(config["split_source"])
        tr, _, te = read_split(dataset, ref)
        y = (dataset.targets - config["low"]) / config["span"]
        refs = np.array([np.flatnonzero(dataset.ids == sid)[0] for sid in config["refs"]])
        trials = json.loads((path / "trials.json").read_text())
        with (ref / "predictions.csv").open() as stream:
            relevant = {int(r["simulation_id"]) for r in csv.DictReader(stream)
                        if split == "random" or r["region"] == "far_both"}
        mask = np.isin(dataset.ids[te], list(relevant))
        saved = list(csv.DictReader((path / "predictions.csv").open()))
        paired = []
        for seed in range(3):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            encoder = Encoder().to(device)
            encoder.load_state_dict(torch.load(path / f"encoder_{seed}.pt", weights_only=True, map_location="cpu"))
            raw = dataset.images["eht"] / config["scale"]
            # Match the canonical batch shape and execution backend for checkpoint replay.
            pixels = np.concatenate([raw, raw[te]])
            with torch.no_grad(), _deterministic_algorithms(device):
                features = encoder.features(torch.tensor(pixels[:, None], device=device)).cpu().numpy().astype(float)
            with np.load(path / f"chart_{seed}.npz") as model:
                z = (features - model["center"]) @ model["basis"]
                anchored = chart_predict(z[te], model["ref_x"], model["ref_y"], model["slopes"])
            diff = z[tr][None] - z[refs, None]
            delta = y[tr][None] - y[refs, None]
            w = np.exp(-np.square(delta).sum(axis=2)/.32) + .015
            a = diff.reshape(-1, z.shape[1])
            b = delta.reshape(-1, 2)
            gram = a.T @ (w.ravel()[:, None] * a)
            chosen = min((r for r in trials if r["method"] == "chart" and r["seed"] == seed), key=lambda r:r["loss"])
            slope = np.linalg.solve(gram + np.eye(len(gram))*chosen["ridge"]*np.trace(gram)/len(gram),
                                    a.T @ (w.ravel()[:, None] * b))
            shared = chart_predict(z[te], z[refs], y[refs], np.stack([slope]*len(refs)))
            predictions = np.stack([anchored, shared]) * config["span"] + config["low"]
            if split != "random":
                predictions = np.clip(predictions, 0, [1, 90])
            original = {int(r["simulation_id"]):[float(r["spin_pred"]),float(r["inclination_pred_deg"])]
                        for r in saved if r["method"] == "chart" and r["seed"] == str(seed)}
            np.testing.assert_allclose(predictions[0], [original[s] for s in dataset.ids[te]], atol=2e-4, rtol=0)
            paired.append(abs(predictions[:, mask] - dataset.targets[te][mask]))
        chart, shared = np.mean(paired, axis=0)
        gains = shared - chart
        draws = np.random.default_rng(20261127).integers(len(gains), size=(3000,len(gains)))
        ci = np.percentile(gains[draws].mean(1), [2.5,97.5],axis=0)
        for j, name in enumerate(("spin","inclination_deg")):
            summary.append(dict(split=split,target=name,chart=chart[:,j].mean(),weighted_tied=shared[:,j].mean(),
                                chart_gain=gains[:,j].mean(),lo95=ci[0,j],hi95=ci[1,j]))
    csv_write(root / "weighted_tied_diagnostic.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path, default=ROOT/"data/regression-results/eht-rival-final")
    run(parser.parse_args().out)
