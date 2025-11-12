"""Core layer implementations for the scratch-built neural network."""
from __future__ import annotations

import numpy as np


class Dense:
    """Fully connected layer with Xavier initialization and L2 regularization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_scale: float | None = None,
        l2_lambda: float = 0.0,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.l2_lambda = l2_lambda

        std = weight_scale if weight_scale is not None else np.sqrt(2.0 / (in_features + out_features))
        self.W = np.random.normal(0.0, std, size=(in_features, out_features))
        self.b = np.zeros((1, out_features), dtype=float)

        self.X: np.ndarray | None = None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X = X
        return X @ self.W + self.b

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        if self.X is None:
            raise ValueError("Forward pass must be called before backward.")

        batch_size = self.X.shape[0]
        self.dW = (self.X.T @ d_out) / batch_size + 2 * self.l2_lambda * self.W
        self.db = np.sum(d_out, axis=0, keepdims=True) / batch_size
        dX = d_out @ self.W.T
        return dX

    def l2_loss(self) -> float:
        return self.l2_lambda * np.sum(self.W**2)


class ReLU:
    """Rectified Linear Unit activation."""

    def __init__(self) -> None:
        self.X: np.ndarray | None = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X = X
        return np.maximum(0, X)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        if self.X is None:
            raise ValueError("Forward pass must be called before backward.")

        dX = d_out.copy()
        dX[self.X <= 0] = 0
        return dX


class Softmax:
    """Softmax activation for multi-class outputs."""

    def __init__(self) -> None:
        self.out: np.ndarray | None = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        shifted = X - np.max(X, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        self.out = probs
        return probs

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out
