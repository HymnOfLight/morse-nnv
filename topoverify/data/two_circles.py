"""Synthetic *two concentric circles* dataset.

This dataset is the numerical witness for the paper's main theorem: there
exists a smooth classifier whose decision boundary has non-trivial first
homology (two independent cycles) **and** whose gradient vanishes on the
boundary.  Concretely:

    - class 0 lives in a thin annulus of radius :math:`r_1`
    - class 1 lives in a thin annulus of radius :math:`r_2 > r_1`
    - the optimal Bayes-style boundary is the union of two concentric
      circles, so :math:`H_1(\\text{boundary}) = \\mathbb{Z}^2`.

We sample inside narrow annuli with a small radial gap between them so the
boundary is naturally two circles rather than a single one.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def generate_two_circles(
    n_samples: int = 400,
    r1: float = 0.5,
    r2: float = 1.0,
    delta: float = 0.15,
    noise: float = 0.0,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample points from two concentric annuli in :math:`[-1.5, 1.5]^2`.

    Parameters
    ----------
    n_samples:
        Total number of samples (split roughly evenly between classes).
    r1, r2:
        Mean radii of the inner and outer rings.  ``r2 > r1`` is required.
    delta:
        Half-width of each annulus.  Points are drawn uniformly in radius from
        ``[r - delta, r + delta]`` so the rings have visible thickness.
    noise:
        Optional additive Gaussian noise on the (x, y) coordinates.
    seed:
        RNG seed.
    """
    if r2 <= r1:
        raise ValueError("Outer radius r2 must be larger than inner radius r1")
    rng = np.random.default_rng(seed)

    n0 = n_samples // 2
    n1 = n_samples - n0

    theta0 = rng.uniform(0, 2 * np.pi, n0)
    rad0 = rng.uniform(r1 - delta, r1 + delta, n0)
    X0 = np.stack([rad0 * np.cos(theta0), rad0 * np.sin(theta0)], axis=-1)

    theta1 = rng.uniform(0, 2 * np.pi, n1)
    rad1 = rng.uniform(r2 - delta, r2 + delta, n1)
    X1 = np.stack([rad1 * np.cos(theta1), rad1 * np.sin(theta1)], axis=-1)

    X = np.concatenate([X0, X1], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(n0), np.ones(n1)], axis=0).astype(np.int64)
    if noise > 0:
        X = X + rng.normal(scale=noise, size=X.shape).astype(np.float32)

    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def two_circles_dataset(
    n_samples: int = 400,
    r1: float = 0.5,
    r2: float = 1.0,
    delta: float = 0.15,
    noise: float = 0.0,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch wrapper around :func:`generate_two_circles`."""
    X, y = generate_two_circles(
        n_samples=n_samples,
        r1=r1,
        r2=r2,
        delta=delta,
        noise=noise,
        seed=seed,
    )
    return torch.from_numpy(X), torch.from_numpy(y)


def boundary_points(
    r1: float = 0.5, r2: float = 1.0, n_per_circle: int = 200
) -> np.ndarray:
    """Return points lying exactly on the two ideal decision circles.

    Useful for verifying that a trained ``CircleNet`` (or any well-fit model)
    has zero gradient on the theoretical boundary.
    """
    theta = np.linspace(0, 2 * np.pi, n_per_circle, endpoint=False)
    inner = np.stack([r1 * np.cos(theta), r1 * np.sin(theta)], axis=-1)
    outer = np.stack([r2 * np.cos(theta), r2 * np.sin(theta)], axis=-1)
    return np.concatenate([inner, outer], axis=0).astype(np.float32)
