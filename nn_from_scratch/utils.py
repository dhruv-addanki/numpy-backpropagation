"""Utility helpers for data preprocessing and reproducibility."""
from __future__ import annotations

import numpy as np


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simple NumPy-based train/test split."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")

    X = np.asarray(X)
    y = np.asarray(y)
    n_samples = X.shape[0]
    rng = np.random.default_rng(random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    split = int(n_samples * (1 - test_size))
    train_idx, test_idx = indices[:split], indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer labels to one-hot encoding."""
    y = np.asarray(y)
    one_hot_matrix = np.zeros((y.shape[0], num_classes), dtype=float)
    one_hot_matrix[np.arange(y.shape[0]), y] = 1.0
    return one_hot_matrix


def set_random_seed(seed: int) -> None:
    np.random.seed(seed)
