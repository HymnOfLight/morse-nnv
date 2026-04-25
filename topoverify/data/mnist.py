"""Small MNIST helper used for the "real" verification experiment.

Loads MNIST through ``torchvision`` if available.  To keep the demo small
and CPU-friendly we restrict the task to a *binary* problem (two digits) and
optionally subsample the training set.

If torchvision is not installed (or the MNIST dataset cannot be downloaded),
:func:`load_mnist_binary` raises an informative error so the caller can fall
back to the synthetic experiments.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch


def _flatten(images: torch.Tensor) -> torch.Tensor:
    return images.reshape(images.shape[0], -1).float() / 255.0


def load_mnist_binary(
    digits: Tuple[int, int] = (3, 8),
    n_train: int = 1000,
    n_test: int = 500,
    root: str = "data_cache",
    seed: int = 0,
    flatten: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x_train, y_train, x_test, y_test) for the binary MNIST task.

    Labels are remapped to ``{0, 1}`` based on the order of ``digits``.
    Pixels are scaled to ``[0, 1]``.
    """
    try:
        from torchvision.datasets import MNIST
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "torchvision is required to load MNIST. Install it via "
            "`pip install torchvision` or pass `--toy` to use the synthetic "
            "two-circles dataset instead."
        ) from exc

    Path(root).mkdir(parents=True, exist_ok=True)
    train = MNIST(root=root, train=True, download=True)
    test = MNIST(root=root, train=False, download=True)

    def _filter(ds, n_keep: int):
        imgs = ds.data
        labels = ds.targets
        mask = (labels == digits[0]) | (labels == digits[1])
        imgs = imgs[mask]
        labels = labels[mask]
        new_labels = torch.where(labels == digits[0], 0, 1)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(imgs))[:n_keep]
        return imgs[idx], new_labels[idx].long()

    x_tr, y_tr = _filter(train, n_train)
    x_te, y_te = _filter(test, n_test)
    if flatten:
        x_tr = _flatten(x_tr)
        x_te = _flatten(x_te)
    else:
        x_tr = x_tr.float() / 255.0
        x_te = x_te.float() / 255.0
    return x_tr, y_tr, x_te, y_te
