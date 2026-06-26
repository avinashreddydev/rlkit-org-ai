"""Gradient-descent trainers for the playground."""
from __future__ import annotations

from .base import Trainer
from .linear import LinearRegression
from .logistic import LogisticRegression

PlaygroundType = str  # "linear" | "logistic"

_REGISTRY: dict[str, type[Trainer]] = {
    "linear": LinearRegression,
    "logistic": LogisticRegression,
}


def make_trainer(kind: str, n_features: int) -> Trainer:
    try:
        cls = _REGISTRY[kind]
    except KeyError:
        raise ValueError(f"unknown playground type: {kind!r}") from None
    return cls(n_features)


def trainer_from_state(kind: str, state: dict) -> Trainer:
    cls = _REGISTRY[kind]
    return cls.from_state(state)


__all__ = [
    "Trainer",
    "LinearRegression",
    "LogisticRegression",
    "make_trainer",
    "trainer_from_state",
]
