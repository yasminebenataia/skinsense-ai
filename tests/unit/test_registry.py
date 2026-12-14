"""Model Registry : model gate (fonction pure) + cycle register -> promote -> rollback sur un MLflow local."""
from __future__ import annotations

import mlflow
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.models import registry
from src.models.registry import quality_gate


@pytest.mark.parametrize("score,latency,parity,champ,expected", [
    (0.80, 20, True, None, True),            # premier modèle au-dessus du seuil
    (0.60, 20, True, None, False),           # sous le seuil min_f1
    (0.80, 2000, True, None, False),         # trop lent
    (0.80, 20, False, None, False),          # parité ONNX cassée
    (0.80, 20, True, 0.85, False),           # régression vs champion
    (0.86, 20, True, 0.85, True),            # amélioration
    (None, 20, True, None, False),           # métrique absente
])
def test_quality_gate(score, latency, parity, champ, expected):
    ok, reasons = quality_gate(score, latency, parity, champ, min_f1=0.7, max_latency_ms=1000, min_gain=0.0)
    assert ok is expected
    assert bool(reasons) is (not expected)


@pytest.fixture
def mlflow_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("MIN_MODEL_F1", "0.5")
    params = {"mlflow": {"tracking_uri": "unused", "experiment_prefix": "test"},
              "registry": {"staging_alias": "challenger", "production_alias": "champion", "min_gain": 0.0},
              "quality": {"min_f1": 0.5, "max_latency_ms": 1000}}
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment("test-skin_type")
    return params


def _run(f1: float) -> str:
    X, y = np.random.rand(20, 3), np.arange(20) % 2
    with mlflow.start_run() as run:
        mlflow.set_tags({"arch": "simple_cnn", "git_commit": "abc", "dvc_data_version": "md5"})
        mlflow.log_metrics({"eval_test_f1_macro": f1, "eval_latency_ms_onnx_cpu": 10.0,
                            "eval_onnx_parity_ok": 1.0})
        mlflow.sklearn.log_model(LogisticRegression().fit(X, y), name="model")
    return run.info.run_id


def test_register_promote_rollback_cycle(mlflow_env):
    params = mlflow_env
    r1 = registry.register("skin_type", params, run_id=_run(0.80))
    assert r1["version"] == 1 and r1["alias"] == "challenger"
    assert registry.register("skin_type", params, run_id=r1["run_id"])["version"] == 1   # idempotent

    d1 = registry.promote("skin_type", params)
    assert d1["promoted"] and d1["champion_version"] is None

    registry.register("skin_type", params, run_id=_run(0.70))                           # moins bon
    d2 = registry.promote("skin_type", params)
    assert not d2["promoted"] and "non-régression" in d2["reasons"][0]
    assert registry.status("skin_type", params)["aliases"] == {"challenger": 2, "champion": 1}

    registry.register("skin_type", params, run_id=_run(0.90))                           # meilleur
    assert registry.promote("skin_type", params)["promoted"]
    assert registry.status("skin_type", params)["aliases"]["champion"] == 3

    rb = registry.rollback("skin_type", params, reason="drift détecté (test)")
    assert rb == {**rb, "from_version": 3, "to_version": 1}                            # previous_champion
    assert registry.status("skin_type", params)["aliases"]["champion"] == 1


def test_register_refuses_model_under_threshold(mlflow_env):
    with pytest.raises(SystemExit):
        registry.register("skin_type", mlflow_env, run_id=_run(0.30))
