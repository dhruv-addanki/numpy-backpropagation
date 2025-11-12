"""Train the scratch neural network on the two-moons dataset."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from nn_from_scratch.model import NeuralNetwork
from nn_from_scratch.utils import set_random_seed, train_test_split


def plot_decision_boundary(model: NeuralNetwork, X: np.ndarray, y: np.ndarray) -> None:
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    preds = model.predict(grid)
    preds = preds.reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, preds, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolor="k", s=20)
    plt.title("Decision Boundary on Two Moons")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.show()


def main() -> None:
    set_random_seed(42)

    X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = NeuralNetwork(
        input_dim=2,
        hidden_dims=[64, 32],
        num_classes=2,
        l2_lambda=1e-4,
        learning_rate=0.01,
        batch_size=32,
        num_epochs=200,
        verbose=True,
    )

    model.fit(X_train, y_train, X_val=X_test, y_val=y_test)
    metrics = model.evaluate(X_test, y_test)
    print(f"Test loss: {metrics['loss']:.4f} - Test accuracy: {metrics['accuracy']:.4f}")

    plot_decision_boundary(model, X, y)


if __name__ == "__main__":
    main()
