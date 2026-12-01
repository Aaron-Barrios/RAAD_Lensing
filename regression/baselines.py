"""Image-only baselines for spin and inclination regression."""

import numpy as np
from scipy.spatial.distance import cdist


Y, X = np.mgrid[-31.5:32:1, -31.5:32:1]
RADIUS = np.hypot(X, Y)
CORNERS = (np.abs(X) > 23) & (np.abs(Y) > 23)
CENTRAL_DISK = RADIUS <= 16


def _weighted_means(weights, total, grids):
    means = np.column_stack([np.einsum("nij,ij->n", weights, grid) for grid in grids])
    np.divide(means, total[:, None], out=means, where=total[:, None] > 0)
    return means


def _features(name, images):
    if name == "corners":
        corner_sd = images[:, CORNERS].std(axis=1)
        return np.log(np.maximum(corner_sd, np.finfo(float).tiny))[:, None]

    positive = np.maximum(images, 0)
    if name == "moments":
        total = positive.sum(axis=(1, 2))
        return _weighted_means(positive, total, (X, Y, X**2, Y**2, X * Y, RADIUS))

    central = positive * CENTRAL_DISK
    total = central.sum(axis=(1, 2))
    difference = np.abs(central - central[:, ::-1, ::-1]).sum(axis=(1, 2))
    asymmetry = np.divide(difference, 2 * total, out=np.zeros_like(total), where=total > 0)
    if name == "asymmetry":
        return asymmetry[:, None]

    x, y, xx, yy, xy = _weighted_means(central, total, (X, Y, X**2, Y**2, X * Y)).T
    covariance = np.empty((len(images), 2, 2))
    covariance[:, 0, 0] = xx - x**2
    covariance[:, 1, 1] = yy - y**2
    covariance[:, 0, 1] = covariance[:, 1, 0] = xy - x * y
    smallest, largest = np.maximum(np.linalg.eigvalsh(covariance), 0).T
    ratio = np.divide(smallest, largest, out=np.ones_like(largest), where=largest > 0)
    elongation = 1 - np.sqrt(ratio)
    spread = np.sqrt(smallest + largest)
    return np.column_stack((asymmetry, elongation, spread))


def fit_predict(name, train_images, train_targets, test_images, *, train_ids=None):
    """Fit a baseline and return predictions in (spin, inclination_deg) order.

    Images must have shape (N, 64, 64). For nearest-neighbor ties, supply
    unique train_ids or pass the training arrays in ascending ID order.
    """
    if name not in ("median", "nearest", "moments", "corners", "asymmetry", "shape"):
        raise ValueError(f"Unknown regression baseline {name!r}")

    train_images = np.asarray(train_images, dtype=np.float64)
    test_images = np.asarray(test_images, dtype=np.float64)
    train_targets = np.asarray(train_targets, dtype=np.float64)
    for images in (train_images, test_images):
        if images.ndim != 3 or images.shape[1:] != (64, 64) or not np.isfinite(images).all():
            raise ValueError("Baseline images must be finite and have shape (N, 64, 64)")
    if (not len(train_images) or train_targets.shape != (len(train_images), 2)
            or not np.isfinite(train_targets).all()):
        raise ValueError("Baseline training targets must be finite and have shape (N, 2), N > 0")

    if name == "median":
        return np.broadcast_to(np.median(train_targets, axis=0), (len(test_images), 2)).copy()

    if name == "nearest":
        if train_ids is not None:
            train_ids = np.asarray(train_ids)
            if train_ids.shape != (len(train_images),) or len(np.unique(train_ids)) != len(train_images):
                raise ValueError("Nearest-neighbor training IDs must be unique and match the training images")
            order = np.argsort(train_ids)
            train_images = train_images[order]
            train_targets = train_targets[order]
        distances = cdist(test_images.reshape(-1, 4096), train_images.reshape(-1, 4096), "sqeuclidean")
        return train_targets[distances.argmin(axis=1)]

    train_features = _features(name, train_images)
    test_features = _features(name, test_images)
    location = train_features.mean(axis=0)
    scale = np.maximum(train_features.std(axis=0), 1e-15)
    train_design = np.column_stack((np.ones(len(train_images)), (train_features - location) / scale))
    test_design = np.column_stack((np.ones(len(test_images)), (test_features - location) / scale))
    coefficients = np.linalg.lstsq(train_design, train_targets, rcond=None)[0]
    return test_design @ coefficients
