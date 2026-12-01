"""The handout's control-only hybrid with an unwhitened quartic forward fit."""
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from . import eht_final, eht_hybrid


def fit(images, labels):
    pooled = eht_hybrid.pixels(images)
    center = pooled.mean(axis=0)
    _, _, directions = np.linalg.svd(pooled - center, full_matrices=False)
    basis = directions[:24].T
    scores = (pooled - center) @ basis
    sites = eht_hybrid.coordinates(labels, cosine=False)
    origin, span = sites.mean(axis=0), np.ptp(sites, axis=0)
    exponents = np.array([(p, q) for p in range(5) for q in range(5 - p)])
    design = eht_hybrid.powers((sites - origin) / span, exponents)
    coef = np.linalg.lstsq(design, scores, rcond=1e-9)[0]
    width = 1.6 * np.array([np.median(np.diff(np.unique(axis))) for axis in sites.T])
    kernel = np.exp(-0.5 * cdist(sites / width, sites / width, "sqeuclidean"))
    weights = solve(kernel + 1e-4 * np.eye(len(labels)), scores - design @ coef,
                    assume_a="pos")
    return dict(center=center, basis=basis, sites=sites, origin=origin, span=span,
                exponents=exponents, coef=coef, width=width, weights=weights,
                cosine=False)


def predict(images, forward_fit, control_folder: Path, bounds):
    direct = eht_final.predict(images, control_folder)
    forward = eht_hybrid.invert(eht_hybrid.pixels(images), forward_fit)
    low, high = bounds
    excess = np.maximum(np.maximum(low - direct, direct - high), 0) / (high - low)
    transition = np.minimum(excess.max(axis=1) / 0.12, 1)[:, None]
    direct_weight = (1 - transition) / 3 + transition * np.array([1 / 3, 0.10])
    return direct_weight * direct + (1 - direct_weight) * forward
