"""Tiny synthetic 2-D datasets for the TopoVerify experiments."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def two_moons(
    n_samples: int = 400, noise: float = 0.15, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Classic two-moons dataset (no scikit-learn dependency)."""
    rng = np.random.default_rng(seed)
    n_a = n_samples // 2
    n_b = n_samples - n_a
    theta_a = rng.uniform(0, np.pi, n_a)
    Xa = np.stack([np.cos(theta_a), np.sin(theta_a)], axis=-1)
    theta_b = rng.uniform(0, np.pi, n_b)
    Xb = np.stack([1.0 - np.cos(theta_b), 0.5 - np.sin(theta_b)], axis=-1)
    X = np.concatenate([Xa, Xb], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(n_a), np.ones(n_b)], axis=0).astype(np.int64)
    X = X + rng.normal(scale=noise, size=X.shape).astype(np.float32)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def ring_dataset(
    n_samples: int = 400, noise: float = 0.07, seed: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """Class 0 lives in a disk, class 1 in a surrounding ring.

    The ring topology is the whole point — a good classifier *must* learn an
    H1 cycle in some intermediate representation, which is exactly what
    :mod:`topoverify.topology.persistence` is built to detect.
    """
    rng = np.random.default_rng(seed)
    n_a = n_samples // 2
    n_b = n_samples - n_a

    r_a = rng.uniform(0.0, 0.45, n_a)
    theta_a = rng.uniform(0, 2 * np.pi, n_a)
    Xa = np.stack([r_a * np.cos(theta_a), r_a * np.sin(theta_a)], axis=-1)

    r_b = rng.uniform(0.85, 1.15, n_b)
    theta_b = rng.uniform(0, 2 * np.pi, n_b)
    Xb = np.stack([r_b * np.cos(theta_b), r_b * np.sin(theta_b)], axis=-1)

    X = np.concatenate([Xa, Xb], axis=0).astype(np.float32)
    y = np.concatenate([np.zeros(n_a), np.ones(n_b)], axis=0).astype(np.int64)
    X = X + rng.normal(scale=noise, size=X.shape).astype(np.float32)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


DATASETS = {
    "moons": two_moons,
    "ring": ring_dataset,
}


def make_dataset(
    name: str = "ring",
    n_samples: int = 400,
    noise: float = 0.07,
    seed: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    fn = DATASETS[name]
    X, y = fn(n_samples=n_samples, noise=noise, seed=seed)
    return torch.from_numpy(X), torch.from_numpy(y)


def train_test_split(
    X: torch.Tensor,
    y: torch.Tensor,
    test_frac: float = 0.25,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]
