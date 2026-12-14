"""Configuration : params.yaml, pipeline DVC, environnements, surcharges, fichiers d'infra."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.apply_params_override import deep_merge
from src.utils.config import aliases, load_params, registry_name, tracking_uri

ROOT = Path(__file__).resolve().parents[2]


def test_params_contains_required_sections():
    p = load_params()
    for key in ("seed", "data", "train", "archs", "cv", "evaluate", "mlflow", "registry", "quality", "monitoring"):
        assert key in p, key
    assert p["archs"]["skin_type"][0] == "simple_cnn"          # baseline en premier
    assert aliases(p) == ("challenger", "champion")
    assert registry_name("skin_type", p) == "skinsense-skin_type"


def test_tracking_uri_precedence(monkeypatch):
    p = {"mlflow": {"tracking_uri": "sqlite:///a.db"}}
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert tracking_uri(p) == "sqlite:///a.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert tracking_uri(p) == "http://mlflow:5000"
    assert tracking_uri(p, "http://cli") == "http://cli"


def test_dvc_pipeline_covers_preprocessing_training_evaluation():
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    assert {"validate", "preprocess", "train", "crossval", "evaluate"} <= set(stages)
    assert "models/${item}/model.onnx" in stages["evaluate"]["do"]["outs"]


def test_ci_override_merge():
    base = load_params()
    merged = deep_merge(base, yaml.safe_load((ROOT / "configs/params.ci.yaml").read_text()))
    assert merged["train"]["smoke"] is True and merged["train"]["skin_type"] == base["train"]["skin_type"]


def test_environment_files_define_env_and_alias():
    for env, alias in (("dev", "champion"), ("staging", "challenger"), ("prod", "champion")):
        text = (ROOT / f"configs/environments/{env}.env").read_text()
        assert f"APP_ENV={env}" in text and f"MODEL_ALIAS={alias}" in text


def test_infra_configs_are_valid():
    for f in [*ROOT.glob("configs/**/*.yml"), ROOT / "prefect.yaml", *ROOT.glob(".github/workflows/*.yml")]:
        assert yaml.safe_load(f.read_text()) is not None, f
    dash = json.loads((ROOT / "configs/grafana/dashboards/skinsense.json").read_text())
    assert dash["uid"] == "skinsense-main" and len(dash["panels"]) > 10
    rules = yaml.safe_load((ROOT / "configs/prometheus/alert_rules.yml").read_text())
    names = {r["alert"] for g in rules["groups"] for r in g["rules"]}
    assert {"DataDriftDetected", "HighErrorRate", "SkinSenseAPIDown"} <= names


def test_prefect_deployments_are_defined():
    from src.pipelines.serve import deployments

    names = {d.name for d in deployments()}
    assert names == {"daily-drift-check", "ct-new-data", "weekly-retraining", "manual-ingestion"}
