# nn_from_scratch

An educational, NumPy-only implementation of a fully connected neural network trained via manual backpropagation. The project demonstrates how multilayer perceptrons work under the hood without relying on deep learning frameworks.

## Features
- Arbitrary-depth MLP with ReLU hidden activations and softmax outputs
- Xavier weight initialization, mini-batch gradient descent, and optional L2 regularization
- Cross-entropy loss, manual gradient computation, and accuracy metric tracking
- Reusable `NeuralNetwork` API plus runnable experiments on the two-moons and Iris datasets

## Requirements
- Python 3.10+
- `numpy`, `matplotlib`, `scikit-learn`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the experiments

Train and visualize on the two-moons dataset:

```bash
python -m experiments.train_moons
```

Train on the Iris dataset:

```bash
python -m experiments.train_iris
```

Each script prints training progress, evaluates on a held-out test split, and reports final metrics. The moons experiment also visualizes the learned decision boundary.
