"""Linear regression: identity activation, mean-squared-error loss."""
from __future__ import annotations

import numpy as np

from .base import Trainer


class LinearRegression(Trainer):
    kind = "linear"

    def activation(self, z: np.ndarray) -> np.ndarray:
        return z
    

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        error = self.predict(X) - y
        return float(np.mean(error**2))
