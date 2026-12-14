"""Configuration de l'API (12-factor : tout vient des variables d'environnement)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", env_file=None, extra="ignore", protected_namespaces=())

    app_env: str = "dev"                         # dev | staging | prod
    app_version: str = "1.0.0"
    model_dir: str = "models/serving"            # <model_dir>/<task>/{model.onnx, model_meta.json}
    tasks: str = "skin_type,skin_problem"
    log_dir: str = "logs"
    log_level: str = "INFO"
    prediction_log: str = "logs/predictions.jsonl"
    feedback_log: str = "logs/feedback.jsonl"
    max_upload_mb: float = 8.0
    min_image_side: int = 32
    low_confidence: float = 0.5
    admin_token: str = ""                         # protège /admin/reload (vide = désactivé hors dev)
    cors_origins: str = "*"

    @property
    def task_list(self) -> list[str]:
        return [t.strip() for t in self.tasks.split(",") if t.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
