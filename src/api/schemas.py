"""Schémas Pydantic (contrat de l'API, documentés automatiquement dans Swagger / OpenAPI)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Task = Literal["skin_type", "skin_problem"]


class TaskPrediction(BaseModel):
    task: Task
    label: str = Field(..., examples=["oily"])
    confidence: float = Field(..., ge=0, le=1, examples=[0.87])
    probabilities: dict[str, float] = Field(..., examples=[{"dry": 0.05, "normal": 0.08, "oily": 0.87}])
    low_confidence: bool = Field(..., description="Vrai si la confiance est sous le seuil configuré")
    model_version: str = Field(..., examples=["3"])
    model_arch: str = Field(..., examples=["convnext_tiny"])


class PredictionResponse(BaseModel):
    request_id: str = Field(..., examples=["9f1c2b4e-3a77-4b7e-9d3a-0c2f5d6e7a81"])
    predictions: dict[str, TaskPrediction]
    latency_ms: float = Field(..., examples=[42.3])
    disclaimer: str = "Prototype académique : ne constitue pas un diagnostic médical."


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    env: str
    app_version: str
    models: dict[str, str] = Field(..., description="tâche -> version servie")
    errors: dict[str, str] = {}


class ModelInfo(BaseModel):
    task: Task
    version: str
    arch: str
    classes: list[str]
    img_size: int
    metrics: dict[str, float] = {}
    mlflow_run_id: str | None = None
    git_commit: str | None = None
    dvc_data_version: str | None = None
    created_at: str | None = None
    alias: str | None = None


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., description="Identifiant renvoyé par /predict")
    task: Task
    true_label: str = Field(..., examples=["dry"])


class FeedbackResponse(BaseModel):
    accepted: bool
    correct: bool | None = None
    live_accuracy: float | None = None


class ErrorResponse(BaseModel):
    detail: str
