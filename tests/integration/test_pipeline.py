"""Pipeline de bout en bout en mode smoke : preprocess -> train -> evaluate -> export -> API.

Exécuté dans un dossier temporaire (sous-processus, comme `dvc repro`) avec un MLflow SQLite local.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.synthetic import make_image

pytestmark = [pytest.mark.integration, pytest.mark.slow]
ROOT = Path(__file__).resolve().parents[2]


def _py(args, cwd, env):
    res = subprocess.run([sys.executable, "-m", *args], cwd=cwd, env=env, capture_output=True, text=True,
                         timeout=900)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    return res


def test_smoke_pipeline_end_to_end(tmp_path, synthetic_roots, monkeypatch):
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    params["data"]["dirs"] = {"skin_type": str(synthetic_roots["skin_type"]),
                              "skin_problem": str(synthetic_roots["skin_problem"])}
    params["train"].update(pretrained=False, smoke=True, smoke_epochs=2, smoke_limit_per_class=8)
    params["mlflow"]["tracking_uri"] = f"sqlite:///{tmp_path}/mlflow.db"
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "SKINSENSE_PARAMS": str(tmp_path / "params.yaml"),
           "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path}/mlflow.db", "MLFLOW_DISABLE_TELEMETRY": "true"}

    _py(["src.features.preprocess", "--task", "skin_type"], tmp_path, env)
    assert (tmp_path / "data/splits/skin_type.csv").is_file()
    _py(["src.models.train", "--task", "skin_type", "--arch", "simple_cnn"], tmp_path, env)
    summary = json.loads((tmp_path / "models/skin_type/train_summary.json").read_text())
    assert summary["arch"] == "simple_cnn" and summary["run_id"]
    _py(["src.models.evaluate", "--task", "skin_type"], tmp_path, env)
    metrics = json.loads((tmp_path / "reports/skin_type/eval_metrics.json").read_text())
    assert metrics["onnx_parity_ok"] is True and 0 <= metrics["test_f1_macro"] <= 1
    meta = json.loads((tmp_path / "models/skin_type/model_meta.json").read_text())
    assert meta["mlflow_run_id"] == summary["run_id"] and meta["classes"] == ["dry", "normal", "oily"]

    # Registry (MLflow) -> export de l'alias champion -> service par l'API
    _py(["src.models.registry", "register", "--task", "skin_type"], tmp_path, env | {"MIN_MODEL_F1": "0"})
    _py(["src.models.registry", "promote", "--task", "skin_type", "--force"], tmp_path, env | {"MIN_MODEL_F1": "0"})
    _py(["src.models.registry", "export", "--task", "skin_type", "--alias", "champion", "--out", "serving"],
        tmp_path, env)
    manifest = json.loads((tmp_path / "serving/skin_type/manifest.json").read_text())
    assert manifest["version"] == 1 and manifest["alias"] == "champion"

    from fastapi.testclient import TestClient

    from src.api.settings import get_settings

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "serving"))
    monkeypatch.setenv("TASKS", "skin_type")
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "logs/p.jsonl"))
    monkeypatch.setenv("FEEDBACK_LOG", str(tmp_path / "logs/f.jsonl"))
    get_settings.cache_clear()
    from src.api.main import app

    buf = io.BytesIO()
    make_image("skin_type", "dry", np.random.default_rng(1)).save(buf, "JPEG")
    with TestClient(app) as client:
        r = client.post("/predict", files={"file": ("x.jpg", buf.getvalue(), "image/jpeg")})
        assert r.status_code == 200 and r.json()["predictions"]["skin_type"]["model_version"] == "1"
    get_settings.cache_clear()
