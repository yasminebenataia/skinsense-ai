"""Fixtures partagées : jeu synthétique, modèles ONNX minuscules, client de l'API."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from src.data.synthetic import generate  # noqa: E402
from src.models.architecture import TASKS, create_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def synthetic_roots(tmp_path_factory) -> dict[str, Path]:
    """<tmp>/skin_type/{dry,normal,oily} et <tmp>/skin_problem/{acne,pigmentation,rougeur} (20 img/classe)."""
    return generate(tmp_path_factory.mktemp("synthetic"), per_class=20, seed=3)


def make_checkpoint(task: str, path: Path, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    meta = TASKS[task]
    model = create_model("simple_cnn", len(meta["classes"]), pretrained=False, drop_rate=0.0).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "simple_cnn", "state_dict": model.state_dict(), "classes": meta["classes"],
                "img_size": meta["img_size"], "mean": meta["mean"], "std": meta["std"],
                "tta": meta["tta_horizontal_flip"]}, path)
    return path


def make_serving_dir(root: Path) -> Path:
    """Exporte un SimpleCNN aléatoire en ONNX + model_meta.json pour chaque tâche (contrat de l'API)."""
    from src.models.architecture import build_model
    from src.models.evaluate import export_onnx

    for task, meta in TASKS.items():
        folder = root / task
        ckpt = make_checkpoint(task, folder / "model.pth")
        model, m = build_model(task, ckpt)
        export_onnx(model, m["img_size"], folder / "model.onnx")
        (folder / "model_meta.json").write_text(json.dumps({
            "task": task, "arch": "simple_cnn", "classes": meta["classes"], "img_size": meta["img_size"],
            "mean": meta["mean"], "std": meta["std"], "tta_horizontal_flip": meta["tta_horizontal_flip"],
            "metrics": {"test_f1_macro": 0.5}, "mlflow_run_id": "test-run", "git_commit": "abc123",
            "dvc_data_version": "md5-test", "model_version": "test"}), encoding="utf-8")
        (folder / "manifest.json").write_text(json.dumps({"task": task, "version": "7", "alias": "champion"}))
        ckpt.unlink()
    return root


@pytest.fixture(scope="session")
def serving_dir(tmp_path_factory) -> Path:
    return make_serving_dir(tmp_path_factory.mktemp("serving"))


@pytest.fixture
def api_client(serving_dir, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api.settings import get_settings

    monkeypatch.setenv("MODEL_DIR", str(serving_dir))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "logs/predictions.jsonl"))
    monkeypatch.setenv("FEEDBACK_LOG", str(tmp_path / "logs/feedback.jsonl"))
    monkeypatch.setenv("APP_ENV", "dev")
    get_settings.cache_clear()
    from src.api.main import app

    with TestClient(app) as client:
        client.log_dir = tmp_path / "logs"
        yield client
    get_settings.cache_clear()
