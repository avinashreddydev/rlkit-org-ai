"""Logistic regression: sigmoid activation, binary cross-entropy loss."""
from __future__ import annotations

import numpy as np

from .base import Trainer

_EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Numerically stable: avoids overflow in exp for large |z|.
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


class LogisticRegression(Trainer):
    kind = "logistic"

    def activation(self, z: np.ndarray) -> np.ndarray:
        return sigmoid(z)

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        p = np.clip(self.predict(X), _EPS, 1 - _EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def predict_class(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict(X) >= threshold).astype(int)
