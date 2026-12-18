"""A neural network built from scratch with NumPy.

Implements a multi-layer perceptron with:
- forward propagation (tanh hidden layer, sigmoid output)
- backpropagation with manually derived gradients
- gradient descent training with binary cross-entropy loss

Trained on the classic "two moons" problem, which a straight line cannot
separate — showing why hidden layers and non-linear activations matter.
"""
from __future__ import annotations

import numpy as np


def make_moons(n: int = 600, noise: float = 0.18, seed: int = 42):
    """Generate the two-moons binary classification dataset."""
    rng = np.random.default_rng(seed)
    n_outer = n // 2
    n_inner = n - n_outer
    outer_angle = rng.uniform(0, np.pi, n_outer)
    inner_angle = rng.uniform(0, np.pi, n_inner)
    outer = np.column_stack([np.cos(outer_angle), np.sin(outer_angle)])
    inner = np.column_stack([1 - np.cos(inner_angle), 0.5 - np.sin(inner_angle)])
    X = np.vstack([outer, inner]) + rng.normal(0, noise, (n, 2))
    y = np.concatenate([np.zeros(n_outer), np.ones(n_inner)]).reshape(-1, 1)
    order = rng.permutation(n)
    return X[order], y[order]


class NeuralNetwork:
    def __init__(self, input_size: int = 2, hidden_size: int = 16,
                 learning_rate: float = 0.5, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.lr = learning_rate
        self.W1 = rng.normal(0, np.sqrt(1 / input_size), (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.normal(0, np.sqrt(1 / hidden_size), (hidden_size, 1))
        self.b2 = np.zeros((1, 1))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(X @ self.W1 + self.b1)
        output = self._sigmoid(hidden @ self.W2 + self.b2)
        return hidden, output

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 3000) -> list[float]:
        losses = []
        n = len(X)
        for epoch in range(epochs):
            hidden, output = self.forward(X)

            # Binary cross-entropy loss
            epsilon = 1e-9
            loss = -np.mean(y * np.log(output + epsilon)
                            + (1 - y) * np.log(1 - output + epsilon))
            if epoch % 500 == 0 or epoch == epochs - 1:
                losses.append(round(float(loss), 4))

            # Backpropagation
            d_output = (output - y) / n                      # dL/dz2
            dW2 = hidden.T @ d_output
            db2 = d_output.sum(axis=0, keepdims=True)
            d_hidden = (d_output @ self.W2.T) * (1 - hidden ** 2)  # tanh'
            dW1 = X.T @ d_hidden
            db1 = d_hidden.sum(axis=0, keepdims=True)

            # Gradient descent update
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
        return losses
