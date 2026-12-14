"""Monitoring : détection de drift (Evidently et repli scipy), lecture des journaux, indicateurs de prod."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import DRIFT_FEATURES, detect_drift, load_current
from src.monitoring.performance import production_metrics

PARAMS = {"monitoring": {"drift_share_threshold": 0.3, "min_samples": 30}}


def _frame(n: int, shift: float = 0.0, seed: int = 0, classes=("dry", "normal", "oily"), p=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {c: rng.normal(0.5 - shift, 0.05, n) for c in DRIFT_FEATURES}
    data["sharpness"] = rng.normal(80 * (1 - shift), 5, n)
    data["prediction"] = rng.choice(classes, n, p=p)
    data["confidence"] = rng.uniform(0.6 - shift, 0.95 - shift, n)
    return pd.DataFrame(data)


@pytest.fixture
def reference_root(tmp_path):
    (tmp_path / "data/reference").mkdir(parents=True)
    (tmp_path / "reports/skin_type").mkdir(parents=True)
    ref = _frame(400, seed=1)
    ref[DRIFT_FEATURES].to_csv(tmp_path / "data/reference/skin_type_features.csv", index=False)
    ref.to_csv(tmp_path / "reports/skin_type/reference_predictions.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("engine", ["scipy", "evidently"])
def test_no_drift_on_same_distribution(reference_root, engine):
    res = detect_drift("skin_type", PARAMS, current=_frame(200, seed=2), root=reference_root,
                       out_dir=reference_root / "out", engine=engine)
    assert res["status"] == "ok" and res["drift_detected"] is False


@pytest.mark.parametrize("engine", ["scipy", "evidently"])
def test_drift_on_shifted_distribution(reference_root, engine):
    res = detect_drift("skin_type", PARAMS, current=_frame(200, shift=0.3, seed=3), root=reference_root,
                       out_dir=reference_root / "out", engine=engine)
    assert res["drift_detected"] is True and res["drift_share"] >= 0.5
    assert (reference_root / "out/drift_skin_type.json").is_file()


def test_prediction_drift_only(reference_root):
    current = _frame(300, seed=4, p=[0.9, 0.05, 0.05])     # mêmes images, classes prédites très différentes
    res = detect_drift("skin_type", PARAMS, current=current, root=reference_root,
                       out_dir=reference_root / "out", engine="scipy")
    assert res["prediction_drift"] is True and res["drift_detected"] is True


def test_insufficient_data(reference_root):
    res = detect_drift("skin_type", PARAMS, current=_frame(5), root=reference_root, out_dir=reference_root / "o")
    assert res["status"].startswith("insufficient_data") and res["drift_detected"] is False


def _write_logs(path, n=40):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for i in range(n):
            fh.write(json.dumps({"ts": f"2026-12-13T10:00:{i:02d}Z", "request_id": str(i), "latency_ms": 20 + i,
                                 "features": {c: 0.5 for c in DRIFT_FEATURES} | {"width": 100, "height": 100,
                                                                                  "aspect_ratio": 1},
                                 "predictions": {"skin_type": {"label": "oily" if i % 2 else "dry",
                                                               "confidence": 0.4 + i / 100,
                                                               "model_version": "3"}}}) + "\n")
        fh.write("ligne corrompue\n")


def test_load_current_parses_jsonl(tmp_path):
    _write_logs(tmp_path / "logs/predictions.jsonl")
    frame = load_current(tmp_path / "logs/predictions.jsonl", "skin_type", window=10)
    assert len(frame) == 10 and set(frame["prediction"]) == {"dry", "oily"}
    assert load_current(tmp_path / "logs/predictions.jsonl", "skin_problem").empty


def test_production_metrics(tmp_path):
    _write_logs(tmp_path / "p.jsonl")
    (tmp_path / "f.jsonl").write_text("\n".join(json.dumps({"task": "skin_type", "correct": c})
                                                for c in (True, True, False, True)))
    res = production_metrics(tmp_path / "p.jsonl", tmp_path / "f.jsonl", low_confidence=0.5)
    st = res["tasks"]["skin_type"]
    assert res["n_predictions"] == 40 and st["live_accuracy"] == 0.75
    assert st["low_confidence_share"] == pytest.approx(10 / 40)
    assert res["latency_ms"]["p50"] == pytest.approx(39.5)
