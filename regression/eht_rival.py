"""Search-free EHT inversion with supervised multiscale features and fixed references."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .data import load_dataset
from .model import _deterministic_algorithms
from .report import csv_write
from .run import ROOT, json_write


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(8, 8, 3, padding=1), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(8 * 16 + 256, 48), nn.SiLU(), nn.Linear(48, 2))

    def features(self, x):
        coarse = nn.functional.avg_pool2d(x, 4)
        fine = nn.functional.avg_pool2d(self.conv(coarse), 4)
        return torch.cat([coarse.flatten(1), fine.flatten(1)], dim=1)

    def forward(self, x):
        return self.head(self.features(x))


def projection(x, dim):
    center = x.mean(0)
    _, s, vt = np.linalg.svd(x - center, full_matrices=False)
    basis = vt[:dim].T / np.maximum(s[:dim] / s[0], 1e-6) ** .5
    return center, basis


def anchors(y):
    goals = np.array([[.5, .5], [0, 0], [0, 1], [1, 0], [1, 1]])
    return cdist(goals, y).argmin(axis=1)


def chart_fit(x, y, refs, tied, ridge):
    dx = x[None] - x[refs, None]
    dy = y[None] - y[refs, None]
    def slope(a, b, weights):
        gram = a.T @ (weights[:, None] * a)
        return np.linalg.solve(gram + np.eye(len(gram)) * ridge * np.trace(gram) / len(gram),
                               a.T @ (weights[:, None] * b))
    if tied:
        shared = slope(dx.reshape(-1, x.shape[1]), dy.reshape(-1, 2), np.ones(dx.shape[:2]).ravel())
        return np.stack([shared] * len(refs))
    return np.stack([slope(a, b, np.exp(-np.square(b).sum(1) / .32) + .015) for a, b in zip(dx, dy)])


def chart_predict(x, ref_x, ref_y, slopes):
    return np.median(ref_y[:, None] + (x[None] - ref_x[:, None]) @ slopes, axis=0)


def kernel_fit(x, y, dim, ridge):
    center, basis = projection(x, dim)
    sites = (x - center) @ basis
    scale = np.median(cdist(sites, sites))
    sites /= scale
    polynomial = np.column_stack([np.ones(len(x)), sites])
    distances = cdist(sites, sites) ** 3
    lhs = np.block([[distances + ridge * np.eye(len(x)), polynomial],
                    [polynomial.T, np.zeros((dim + 1, dim + 1))]])
    coef = np.linalg.solve(lhs, np.vstack([y, np.zeros((dim + 1, y.shape[1]))]))
    return dict(center=center, basis=basis / scale, sites=sites, coef=coef)


def kernel_predict(x, center, basis, sites, coef):
    z = (x - center) @ basis
    return np.column_stack([cdist(z, sites) ** 3, np.ones(len(z)), z]) @ coef


def multiscale_features(pixels):
    """Concatenate signed 16 × 16 full-frame and 20 × 20 central pools."""
    def pool(x, size):
        n, h, w = x.shape
        return x.reshape(n, h//size, size, w//size, size).mean((2, 4)).reshape(n, -1)

    return np.column_stack([pool(pixels, 4), pool(pixels[:, 12:52, 12:52], 2)]).astype(float)


def read_split(dataset, ref):
    with (ref / "split.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Split contains repeated simulation IDs in {ref}")
    lookup = {sid: idx for idx, sid in enumerate(dataset.ids)}
    return tuple(np.array([lookup[int(r["id"])] for r in rows if r["partition"] == role])
                 for role in ("train", "validation", "test"))


def run(dataset, name, ref, out, device):
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((ref / "config.json").read_text())
    if (config["archive_sha256"], config["dataset_sha256"]) != (dataset.archive_sha256, dataset.dataset_sha256):
        raise ValueError(f"Reference archive mismatch in {ref}")
    tr, va, te = read_split(dataset, ref)
    raw = dataset.images["eht"] / config["scale"]
    masked = raw[te].copy()
    for row in (slice(9), slice(-9, None)):
        for col in (slice(9), slice(-9, None)):
            masked[:, row, col] = 0
    pixels = np.concatenate([raw, masked])
    mask_ids = np.arange(len(raw), len(pixels))
    lo = dataset.targets[tr].min(0)
    span = np.ptp(dataset.targets[tr], axis=0)
    y = (dataset.targets - lo) / span
    refs = anchors(y[tr])
    trials, rows = [], []
    def record(method, seed, pred):
        physical = pred * span + lo
        if name != "random":
            physical = np.clip(physical, 0, [1, 90])
        for idx, p, masked_p in zip(te, physical[te], physical[mask_ids], strict=True):
            rows.append(dict(method=method, seed=seed, simulation_id=dataset.ids[idx], spin=dataset.targets[idx, 0],
                             inclination_deg=dataset.targets[idx, 1], spin_pred=p[0], inclination_pred_deg=p[1],
                             masked_spin_pred=masked_p[0], masked_inclination_pred_deg=masked_p[1]))

    img_features = multiscale_features(pixels)
    inner = tr
    if name != "random":
        grid = dataset.grid[tr]
        keep = ((grid >= grid.min(0)+2) & (grid <= grid.max(0)-2)).all(1)
        inner, outer = tr[keep], tr[~keep]
    best = np.inf
    for dim in (4, 8, 16, 32):
        for ridge in (1e-9, 1e-5, .001):
            model = kernel_fit(img_features[tr], y[tr], dim, ridge)
            loss = abs(kernel_predict(img_features[va], **model) - y[va]).mean()
            if name != "random":
                inner_model = kernel_fit(img_features[inner], y[inner], dim, ridge)
                loss = .5 * (loss + abs(kernel_predict(img_features[outer], **inner_model) - y[outer]).mean())
            trials.append(dict(method="kernel", dim=dim, ridge=ridge, loss=loss))
            if loss < best:
                best, selected = loss, model
    np.savez(out / "kernel.npz", **selected)
    record("kernel", "", kernel_predict(img_features, **selected))
    x = torch.tensor(pixels[:, None], device=device)
    labels = torch.tensor(y, dtype=torch.float32, device=device)
    for seed in range(3):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Encoder().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
        best = np.inf
        for step in range(1, 1201):
            ids = rng.choice(tr, 64, replace=False)
            opt.zero_grad()
            (model(x[ids]) - labels[ids]).square().mean().backward()
            opt.step()
            if step == 800:
                opt.param_groups[0]["lr"] = .0004
            if step % 40 == 0:
                with torch.no_grad():
                    loss = (model(x[va])-labels[va]).abs().mean().item()
                trials.append(dict(method="direct", seed=seed, step=step, loss=loss))
                if loss < best:
                    best = loss
                    torch.save(model.state_dict(), out / f"encoder_{seed}.pt")
        model.load_state_dict(torch.load(out / f"encoder_{seed}.pt", weights_only=True))
        with torch.no_grad():
            record("direct", seed, model(x).cpu().numpy())
            features = model.features(x).cpu().numpy().astype(float)
        for method in ("chart", "tied"):
            best = np.inf
            for dim in (8, 24, 48):
                center, basis = projection(features[tr], dim)
                z = (features - center) @ basis
                for ridge in (1e-8, 1e-4):
                    slopes = chart_fit(z[tr], y[tr], refs, method == "tied", ridge)
                    pred = chart_predict(z[va], z[tr][refs], y[tr][refs], slopes)
                    loss = abs(pred - y[va]).mean()
                    trials.append(dict(method=method, seed=seed, dim=dim, ridge=ridge, loss=loss))
                    if loss < best:
                        best = loss
                        selected = dict(center=center, basis=basis, ref_x=z[tr][refs], ref_y=y[tr][refs], slopes=slopes)
            np.savez(out / f"{method}_{seed}.npz", **selected)
            record(method, seed, chart_predict((features-selected["center"]) @ selected["basis"],
                   selected["ref_x"], selected["ref_y"], selected["slopes"]))
        print(name, seed, "complete", flush=True)
    csv_write(out / "predictions.csv", rows)
    json_write(out / "trials.json", trials)
    json_write(out / "config.json", dict(scale=config["scale"], low=lo.tolist(), span=span.tolist(),
               refs=dataset.ids[tr][refs].tolist(), archive_sha256=dataset.archive_sha256, split_source=str(ref)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"data/regression-results/eht-rival-final")
    args = parser.parse_args()
    dataset = load_dataset(ROOT/"data/dataset.zip")
    base = ROOT/"data/regression-results"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with _deterministic_algorithms(device):
        for name in ("random", "central", "shifted"):
            ref = base/"eht-forward-search" if name == "random" else base/"eht-extrapolation"/name
            run(dataset, name, ref, args.out/name, device)


if __name__ == "__main__":
    main()
