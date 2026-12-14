"""Chargement centralisé de la configuration (params.yaml + variables d'environnement).

Règle : params.yaml décrit l'expérience (suivi par DVC) ; les variables d'environnement
décrivent l'ENVIRONNEMENT (dev / staging / prod) et ont priorité (ex. MLFLOW_TRACKING_URI).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = ROOT / "params.yaml"


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path or os.getenv("SKINSENSE_PARAMS", DEFAULT_PARAMS))
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def tracking_uri(params: dict | None = None, override: str | None = None) -> str:
    """CLI > MLFLOW_TRACKING_URI > params.yaml."""
    if override:
        return override
    if os.getenv("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    params = params or load_params()
    return params["mlflow"]["tracking_uri"]


def registry_name(task: str, params: dict | None = None) -> str:
    params = params or load_params()
    return f"{params['mlflow']['experiment_prefix']}-{task}"


def aliases(params: dict | None = None) -> tuple[str, str]:
    """(alias staging, alias production) — par défaut challenger / champion (convention du cours)."""
    params = params or load_params()
    reg = params.get("registry", {})
    return reg.get("staging_alias", "challenger"), reg.get("production_alias", "champion")
