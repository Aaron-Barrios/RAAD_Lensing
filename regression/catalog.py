"""Training-only, PSF-marginalized template matching for the synthetic image family."""

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.linalg import eigh
from scipy.spatial import cKDTree


def pooled(images):
    crop = images[..., 12:52, 12:52]
    return crop.reshape(*crop.shape[:-2], 20, 2, 20, 2).mean(axis=(-1, -3)).reshape(-1, 400)


def candidate_grid(lo, hi):
    # Use a common physical lattice whose bounded rectangle includes both training edges.
    divisions = 140
    axes = []
    for lower, upper in zip((np.array([0., 0.]) - lo) / (hi - lo), (np.array([1., 90.]) - lo) / (hi - lo)):
        indices = np.arange(np.ceil(lower * divisions), np.floor(upper * divisions) + 1)
        axes.append(indices / divisions)
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    inside = ((grid >= 0) & (grid <= 1)).all(axis=1)
    return grid[inside], grid


def fit_catalog(blurred_train, clean_train, targets, validation, validation_targets):
    """Choose one smoothing value inside the block and reuse it for both searches."""
    x = np.stack([pooled(images) for images in blurred_train]).astype(np.float64)
    center = x.mean(axis=(0, 1))
    flat = (x - center).reshape(-1, 400)
    _, basis = eigh(flat.T @ flat, subset_by_index=(376, 399))
    features = (x - center) @ basis
    val_features = (pooled(validation) - center) @ basis
    lo, hi = targets.min(axis=0), targets.max(axis=0)
    span = hi - lo
    coordinates = (targets - lo) / span
    bounded, extended = candidate_grid(lo, hi)

    def inverse(predictors, grid, features):
        tree = cKDTree(np.concatenate([predict(grid) for predict in predictors]))
        distance, index = tree.query(features, workers=4)
        return grid[index % len(grid)], distance

    scores, models = {}, {}
    for strength in (1e-7, 1e-5, 1e-3):
        interpolators = [RBFInterpolator(coordinates, data, smoothing=strength) for data in features]
        match, _ = inverse(interpolators, bounded, val_features)
        error = np.abs((match * span + lo).reshape(*validation.shape[:2], 2) - validation_targets)
        scores[strength] = float((error.mean(axis=(0, 1)) / span).sum())
        models[strength] = interpolators
    selected = min(scores, key=scores.get)

    clean = clean_train.reshape(len(clean_train), -1).astype(np.float64)
    clean_center = clean.mean(axis=0)
    clean -= clean_center
    n_components = min(48, len(clean) - 1)
    values, vectors = eigh(clean @ clean.T, subset_by_index=(len(clean) - n_components, len(clean) - 1))
    valid = values > np.finfo(float).eps * values[-1] * len(clean)
    clean_basis = vectors[:, valid].T @ clean / np.sqrt(values[valid])[:, None]
    decoder = RBFInterpolator(coordinates, clean @ clean_basis.T, smoothing=1e-7)

    def predict(images, *, extrapolate):
        shape = images.shape[:2]
        feat = (pooled(images) - center) @ basis
        grid = extended if extrapolate else bounded
        loc, _ = inverse(models[selected], grid, feat)
        unique, back = np.unique(loc, axis=0, return_inverse=True)
        pixels = (decoder(unique) @ clean_basis + clean_center).astype(np.float32)[back]
        return (loc * span + lo).reshape(*shape, 2), pixels.reshape(*shape, 64, 64)

    return predict, dict(smoothing=selected, validation_grid_scores=scores, bounded_candidates=len(bounded),
                         extended_candidates=len(extended))
