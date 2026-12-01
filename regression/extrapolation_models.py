"""Matched inverse and forward models for the extrapolation comparison."""

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.linalg import eigh
from scipy.spatial import cKDTree
import torch
from torch import nn

from .catalog import pooled


def fit_features(blurred):
    values = np.stack([pooled(images) for images in blurred]).astype(np.float64)
    center = values.mean(axis=(0, 1))
    flat = (values - center).reshape(-1, 400)
    _, basis = eigh(flat.T @ flat, subset_by_index=(376, 399))

    def encode(images):
        return (pooled(images) - center) @ basis

    return (values - center) @ basis, encode, center, basis


def search(grid, templates, features):
    """Choose parameters and beam by nearest feature vector on a common grid."""
    tree = cKDTree(templates.transpose(1, 0, 2).reshape(-1, features.shape[-1]))
    _, indices = tree.query(features, workers=4)
    return grid[indices % len(grid)]


def rbf_models(coordinates, features):
    for smooth in (1e-7, 1e-5, .001):
        fits = [RBFInterpolator(coordinates, image, smoothing=smooth) for image in features]
        yield smooth, lambda rows, fits=fits: np.stack([fit(rows) for fit in fits], axis=1)


def polynomial_models(coordinates, features):
    def basis(rows):
        a, i = (2 * rows - 1).T
        return np.stack((np.ones_like(a), a, i, a * i, a * a, i * i), axis=1)

    design = basis(coordinates)
    targets = features.transpose(1, 0, 2).reshape(len(coordinates), -1)
    for strength in (0., 1e-3, .1):
        penalty = np.diag([0, 1, 1, 1, 1, 1]) * strength
        weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
        yield strength, lambda rows, weights=weights: (basis(rows) @ weights).reshape(-1, 3, 24)


def select_forward(candidates, grid, val_features, val_targets, normalize):
    scores = {}
    best_score = float("inf")
    for option, model in candidates:
        estimate = search(grid, model(grid), val_features)
        score = float(np.abs(estimate - normalize(val_targets)).mean(axis=0).sum())
        scores[str(option)] = score
        if score < best_score:
            best_score, best_model, best_option = score, model, option
    return best_model, best_option, scores


def make_mlp(incoming, width, outgoing, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return nn.Sequential(nn.Linear(incoming, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                             nn.Linear(width, outgoing))


def neural_forward(coordinates, features, seed, device, *, width=96, checkpoints=(400, 800, 1200, 1600)):
    """Fit the forward MLP to the supplied training features and yield fixed checkpoints."""
    channels, _, components = features.shape
    target = features.transpose(1, 0, 2).reshape(len(coordinates), -1)
    center = target.mean(axis=0)
    # One scalar preserves the relative weighting of PCA components in the search.
    scale = np.sqrt(np.square(target - center).mean())
    x = torch.as_tensor(2 * coordinates - 1, dtype=torch.float32, device=device)
    y = torch.as_tensor((target - center) / scale, dtype=torch.float32, device=device)
    model = make_mlp(2, width, channels * components, seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
    for step in range(1, max(checkpoints) + 1):
        optimizer.zero_grad(set_to_none=True)
        (model(x) - y).square().mean().backward()
        optimizer.step()
        if step in checkpoints:
            copy = make_mlp(2, width, channels * components, seed).to(device)
            copy.load_state_dict(model.state_dict())

            @torch.inference_mode()
            def predict(rows, *, model=copy):
                tensor = torch.as_tensor(2 * rows - 1, dtype=torch.float32, device=device)
                outputs = torch.cat([model(chunk) for chunk in tensor.split(8192)]).cpu().numpy()
                return (outputs * scale + center).reshape(-1, channels, components)

            yield step, predict


def tangent_extension(model, rows):
    """Continue the local slope from the face of the training rectangle."""
    clipped = rows.clip(0, 1)
    base = model(clipped)
    result = base.copy()
    eps = 1e-3
    for axis in range(rows.shape[1]):
        outside = rows[:, axis] != clipped[:, axis]
        if not outside.any():
            continue
        boundary = clipped[outside]
        inside = boundary.copy()
        direction = np.where(boundary[:, axis] == 0, 1., -1.)
        inside[:, axis] += eps * direction
        slope = (model(inside) - base[outside]) / (eps * direction[:, None, None])
        result[outside] += slope * (rows[outside, axis] - boundary[:, axis])[:, None, None]
    return result


def feature_inverse(train_x, train_y, val_x, val_y, seed, device):
    """Learn parameters directly from the same 24 PCA features as the catalog."""
    center = train_x.mean(axis=0)
    scale = np.maximum(train_x.std(axis=0), .02 * train_x.std(axis=0).max())

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    x, y = tensor((train_x - center) / scale), tensor(train_y)
    xv, yv = tensor((val_x - center) / scale), tensor(val_y)
    model = make_mlp(24, 96, 2, seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    rng = torch.Generator().manual_seed(seed)
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, 241):
        order = torch.randperm(len(x), generator=rng).to(device)
        for rows in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            (model(x[rows]) - y[rows]).square().mean().backward()
            optimizer.step()
        with torch.inference_mode():
            loss = (model(xv) - yv).abs().mean().item()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)

    @torch.inference_mode()
    def predict(values):
        return model(tensor((values - center) / scale)).cpu().numpy()

    return predict, best_epoch, best_loss, dict(center=center, scale=scale, state=best_state)
