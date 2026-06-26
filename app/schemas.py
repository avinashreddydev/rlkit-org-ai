"""Request/response models for the playground API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PlaygroundType = Literal["linear", "logistic"]


class Hyperparams(BaseModel):
    learning_rate: float = Field(0.1, gt=0, le=10)
    epochs: int = Field(100, ge=1)


class Dataset(BaseModel):
    """Feature matrix X (n_samples x n_features) and target vector y."""

    X: list[list[float]]
    y: list[float]


class CreatePlayground(BaseModel):
    type: PlaygroundType
    name: str | None = None
    dataset: Dataset | None = None
    hyperparams: Hyperparams = Field(default_factory=Hyperparams)


class TrainRequest(BaseModel):
    # Override the configured epoch count for this call (e.g. animate 1 epoch at a time).
    epochs: int | None = Field(None, ge=1)
    learning_rate: float | None = Field(None, gt=0, le=10)
    reset: bool = False


class PredictRequest(BaseModel):
    X: list[list[float]]


class SaveRequest(BaseModel):
    user_id: str


# --- responses ---------------------------------------------------------------
class DatasetSummary(BaseModel):
    n_samples: int
    n_features: int


class PlaygroundState(BaseModel):
    id: str
    type: PlaygroundType
    name: str | None
    hyperparams: Hyperparams
    weights: list[float]
    bias: float
    dataset: DatasetSummary | None
    loss_history: list[float]
    epochs_trained: int
    current_loss: float | None
    created_at: str
    updated_at: str


class TrainResult(BaseModel):
    id: str
    epochs_run: int
    epochs_trained: int
    loss_history: list[float]
    current_loss: float
    weights: list[float]
    bias: float


class PredictResult(BaseModel):
    predictions: list[float]
    classes: list[int] | None = None  # only for logistic


class SavedPlaygroundOut(BaseModel):
    id: str
    user_id: str
    type: PlaygroundType
    name: str | None
    saved_at: str
