"""Base trainer: shared weight/bias state and the gradient-descent loop."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Trainer(ABC):
    """A linear model y = f(X @ w + b) trained with batch gradient descent.

    Weights live in memory; loss is recorded per epoch so the frontend can
    animate the training curve.
    """

    kind: str = "base"

    def __init__(self, n_features: int) -> None:
        self.n_features = n_features
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0

    # --- model-specific pieces -------------------------------------------------
    @abstractmethod
    def activation(self, z: np.ndarray) -> np.ndarray:
        """Map the linear output z = X@w + b to predictions."""

    @abstractmethod
    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Scalar loss over the batch (MSE / binary cross-entropy)."""

    # --- shared training loop --------------------------------------------------
    def _linear(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.activation(self._linear(X))

    def fit_epochs(
        self, X: np.ndarray, y: np.ndarray, learning_rate: float, epochs: int
    ) -> list[float]:
        """Run `epochs` gradient-descent steps, returning loss after each epoch.

        The gradient of MSE and of binary cross-entropy w.r.t. (w, b) is the same
        shape — ``X.T @ (pred - y) / n`` — which is why this loop is shared.
        """
        n = X.shape[0]
        history: list[float] = []
        for _ in range(epochs):
            pred = self.predict(X)
            error = pred - y
            grad_w = (X.T @ error) / n
            grad_b = float(np.sum(error) / n)
            self.w -= learning_rate * grad_w
            self.b -= learning_rate * grad_b
            history.append(self.loss(X, y))
        return history

    def reset(self) -> None:
        self.w = np.zeros(self.n_features, dtype=np.float64)
        self.b = 0.0

    # --- (de)serialization for persistence ------------------------------------
    def to_state(self) -> dict:
        return {"kind": self.kind, "n_features": self.n_features, "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_state(cls, state: dict) -> "Trainer":
        obj = cls(int(state["n_features"]))
        obj.w = np.asarray(state["w"], dtype=np.float64)
        obj.b = float(state["b"])
        return obj
