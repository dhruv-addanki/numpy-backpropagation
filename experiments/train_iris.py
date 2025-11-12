"""Train the scratch neural network on the Iris dataset."""
from __future__ import annotations

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

from nn_from_scratch.model import NeuralNetwork
from nn_from_scratch.utils import set_random_seed, train_test_split


def main() -> None:
    set_random_seed(42)

    data = load_iris()
    X = data.data
    y = data.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = NeuralNetwork(
        input_dim=X.shape[1],
        hidden_dims=[32, 16],
        num_classes=3,
        l2_lambda=1e-4,
        learning_rate=0.01,
        batch_size=16,
        num_epochs=200,
        verbose=True,
    )

    model.fit(X_train, y_train, X_val=X_test, y_val=y_test)
    metrics = model.evaluate(X_test, y_test)
    print(f"Test loss: {metrics['loss']:.4f} - Test accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
