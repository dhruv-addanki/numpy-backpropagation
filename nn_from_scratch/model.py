"""High-level NeuralNetwork class built from simple NumPy layers."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .layers import Dense, ReLU, Softmax
from .losses import cross_entropy_grad, cross_entropy_loss
from .metrics import accuracy


class NeuralNetwork:
    """Fully connected neural network trained via manual backpropagation."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        num_classes: int,
        l2_lambda: float = 0.0,
        learning_rate: float = 0.01,
        batch_size: int = 32,
        num_epochs: int = 100,
        verbose: bool = True,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.l2_lambda = l2_lambda
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.verbose = verbose

        self.layers = self._build_layers()
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

    def _build_layers(self) -> List[object]:
        layers: List[object] = []
        prev_dim = self.input_dim
        for hidden_dim in self.hidden_dims:
            layers.append(Dense(prev_dim, hidden_dim, l2_lambda=self.l2_lambda))
            layers.append(ReLU())
            prev_dim = hidden_dim
        layers.append(Dense(prev_dim, self.num_classes, l2_lambda=self.l2_lambda))
        layers.append(Softmax())
        return layers

    def _forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def _backward(self, d_out: np.ndarray) -> None:
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)

    def _compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        data_loss = cross_entropy_loss(probs, y)
        reg_loss = sum(layer.l2_loss() for layer in self.layers if isinstance(layer, Dense))
        return data_loss + reg_loss

    def _update_params(self) -> None:
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.W -= self.learning_rate * layer.dW
                layer.b -= self.learning_rate * layer.db

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict[str, List[float]]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        N = X.shape[0]

        for epoch in range(1, self.num_epochs + 1):
            indices = np.random.permutation(N)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for start in range(0, N, self.batch_size):
                end = start + self.batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                probs = self._forward(X_batch)
                grad = cross_entropy_grad(probs, y_batch)
                self._backward(grad)
                self._update_params()

            train_metrics = self.evaluate(X, y)
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])

            if X_val is not None and y_val is not None:
                val_metrics = self.evaluate(X_val, y_val)
                self.history["val_loss"].append(val_metrics["loss"])
                self.history["val_acc"].append(val_metrics["accuracy"])
            else:
                val_metrics = None
                self.history["val_loss"].append(np.nan)
                self.history["val_acc"].append(np.nan)

            if self.verbose:
                msg = (
                    f"Epoch {epoch}/{self.num_epochs} - "
                    f"loss: {train_metrics['loss']:.4f} - acc: {train_metrics['accuracy']:.4f}"
                )
                if val_metrics is not None:
                    msg += (
                        f" - val_loss: {val_metrics['loss']:.4f}"
                        f" - val_acc: {val_metrics['accuracy']:.4f}"
                    )
                print(msg)

        return self.history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self._forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        probs = self._forward(X)
        loss = self._compute_loss(probs, y)
        y_pred = np.argmax(probs, axis=1)
        acc = accuracy(y_pred, y)
        return {"loss": loss, "accuracy": acc}
