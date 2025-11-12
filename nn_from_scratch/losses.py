"""Loss functions for the neural network."""
from __future__ import annotations

import numpy as np


def cross_entropy_loss(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute mean cross-entropy loss for integer labels."""
    N = y_true.shape[0]
    correct_log_probs = -np.log(probs[np.arange(N), y_true] + 1e-15)
    return float(np.sum(correct_log_probs) / N)


def cross_entropy_grad(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Gradient of cross-entropy with softmax probabilities."""
    N = y_true.shape[0]
    grad = probs.copy()
    grad[np.arange(N), y_true] -= 1
    grad /= N
    return grad
