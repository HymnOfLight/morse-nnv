"""Datasets used by the TopoVerify experiments.

Re-exports the historical 2-D synthetic datasets (`ring`, `moons`) plus the
two-circles dataset (used to numerically reproduce the paper's main theorem)
and a small MNIST helper for the harder "real" experiments.
"""
from .synthetic import (
    DATASETS,
    make_dataset,
    ring_dataset,
    train_test_split,
    two_moons,
)
from .two_circles import generate_two_circles, two_circles_dataset
from .mnist import load_mnist_binary

__all__ = [
    "DATASETS",
    "make_dataset",
    "ring_dataset",
    "two_moons",
    "train_test_split",
    "generate_two_circles",
    "two_circles_dataset",
    "load_mnist_binary",
]
