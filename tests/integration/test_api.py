"""Tests d'intégration de l'API : endpoints, validation des payloads, latence, monitoring."""
from __future__ import annotations

import io
import json
import statistics
import time

import numpy as np
import pytest
from PIL import Image

from src.data.synthetic import make_image

pytestmark = pytest.mark.integration


def _jpeg(task="skin_type", label="oily", seed=0, size=None) -> bytes:
    img = make_image(task, label, np.random.default_rng(seed))
    if size:
        img = img.resize(size)
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def _post(client, data: bytes, ctype="image/jpeg", path="/predict", **kw):
    return client.post(path, files={"file": ("photo.jpg", data, ctype)}, **kw)


# ---------------------------------------------------------------------------- santé
def test_health_and_ready(api_client):
    h = api_client.get("/health").json()
    assert h["status"] == "ok" and h["models"] == {"skin_type": "7", "skin_problem": "7"}
    r = api_client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True


def test_ready_returns_503_without_models(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api.settings import get_settings

    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "vide"))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "p.jsonl"))
    monkeypatch.setenv("FEEDBACK_LOG", str(tmp_path / "f.jsonl"))
    get_settings.cache_clear()
    from src.api.main import app

    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
        assert client.get("/health").json()["status"] == "degraded"
        assert _post(client, _jpeg()).status_code == 503
    get_settings.cache_clear()


# ---------------------------------------------------------------------------- prédiction
def test_predict_returns_both_tasks_with_valid_probabilities(api_client):
    r = _post(api_client, _jpeg())
    assert r.status_code == 200
    body = r.json()
    assert set(body["predictions"]) == {"skin_type", "skin_problem"}
    for task, classes in (("skin_type", {"dry", "normal", "oily"}),
                          ("skin_problem", {"acne", "pigmentation", "rougeur"})):
        p = body["predictions"][task]
        assert p["label"] in classes and set(p["probabilities"]) == classes
        assert sum(p["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
        assert p["confidence"] == max(p["probabilities"].values())
        assert p["model_version"] == "7" and p["model_arch"] == "simple_cnn"
    assert body["request_id"] and body["latency_ms"] > 0 and "diagnostic" in body["disclaimer"]


def test_predict_single_task_and_task_filter(api_client):
    assert set(_post(api_client, _jpeg(), path="/predict/skin_problem").json()["predictions"]) == {"skin_problem"}
    r = _post(api_client, _jpeg(), params={"tasks": ["skin_type"]})
    assert set(r.json()["predictions"]) == {"skin_type"}
    assert _post(api_client, _jpeg(), path="/predict/inconnue").status_code == 422


def test_predict_png_and_rgba_are_accepted(api_client):
    buf = io.BytesIO()
    Image.new("RGBA", (64, 64), (200, 150, 120, 255)).save(buf, "PNG")
    assert _post(api_client, buf.getvalue(), "image/png").status_code == 200


@pytest.mark.parametrize("data,ctype,status", [
    (b"bonjour", "text/plain", 415),              # mauvais type MIME
    (b"pas une image", "image/jpeg", 400),        # contenu illisible
    (b"", "image/jpeg", 400),                     # fichier vide
])
def test_predict_rejects_invalid_payloads(api_client, data, ctype, status):
    r = _post(api_client, data, ctype)
    assert r.status_code == status and "detail" in r.json()


def test_predict_rejects_tiny_image_and_missing_file(api_client):
    assert _post(api_client, _jpeg(size=(16, 16))).status_code == 400
    assert api_client.post("/predict").status_code == 422


def test_predict_rejects_oversized_upload(api_client):
    api_client.app.state.skinsense.settings.max_upload_mb = 0.001
    try:
        assert _post(api_client, _jpeg()).status_code == 413
    finally:
        api_client.app.state.skinsense.settings.max_upload_mb = 8.0


def test_prediction_latency_budget(api_client):
    """Latence de bout en bout (2 modèles, TTA, logging) : p95 < 500 ms sur CPU."""
    data = _jpeg()
    _post(api_client, data)                       # échauffement
    durations = []
    for _ in range(15):
        t0 = time.perf_counter()
        assert _post(api_client, data).status_code == 200
        durations.append((time.perf_counter() - t0) * 1000)
    p95 = sorted(durations)[int(0.95 * len(durations)) - 1]
    assert p95 < 500, f"p95={p95:.0f} ms (médiane {statistics.median(durations):.0f} ms)"


# ---------------------------------------------------------------------------- monitoring
def test_predictions_are_logged_with_features(api_client):
    rid = _post(api_client, _jpeg()).json()["request_id"]
    lines = (api_client.log_dir / "predictions.jsonl").read_text().strip().splitlines()
    record = json.loads(lines[-1])
    assert record["request_id"] == rid
    assert {"brightness", "contrast", "sharpness"} <= set(record["features"])
    assert set(record["predictions"]) == {"skin_type", "skin_problem"}


def test_metrics_endpoint_exposes_ml_metrics(api_client):
    _post(api_client, _jpeg())
    text = api_client.get("/metrics").text
    for metric in ("skinsense_predictions_total", "skinsense_inference_duration_seconds_bucket",
                   "skinsense_prediction_confidence_bucket", "skinsense_http_requests_total",
                   'skinsense_model_info{arch="simple_cnn",env="dev",task="skin_type",version="7"}',
                   "skinsense_models_ready 1.0"):
        assert metric in text, metric


def test_feedback_updates_live_accuracy(api_client):
    body = _post(api_client, _jpeg()).json()
    predicted = body["predictions"]["skin_type"]["label"]
    other = next(c for c in ("dry", "normal", "oily") if c != predicted)
    ok = api_client.post("/feedback", json={"request_id": body["request_id"], "task": "skin_type",
                                            "true_label": predicted}).json()
    ko = api_client.post("/feedback", json={"request_id": body["request_id"], "task": "skin_type",
                                            "true_label": other}).json()
    assert ok["correct"] is True and ko["correct"] is False and ko["live_accuracy"] == pytest.approx(0.5)
    unknown = api_client.post("/feedback", json={"request_id": "x", "task": "skin_type", "true_label": "dry"})
    assert unknown.json()["correct"] is None
    bad = api_client.post("/feedback", json={"request_id": "x", "task": "skin_type", "true_label": "chat"})
    assert bad.status_code == 422


def test_alertmanager_webhook(api_client):
    payload = {"alerts": [{"status": "firing", "labels": {"alertname": "DataDriftDetected", "severity": "warning"},
                           "annotations": {"summary": "drift"}}]}
    assert api_client.post("/monitoring/alerts", json=payload).json() == {"received": 1}
    assert 'skinsense_alerts_received_total{alertname="DataDriftDetected",status="firing"}' in \
        api_client.get("/metrics").text


# ---------------------------------------------------------------------------- modèles & doc
def test_model_info_exposes_lineage(api_client):
    info = {m["task"]: m for m in api_client.get("/model-info").json()}
    assert info["skin_type"]["mlflow_run_id"] == "test-run" and info["skin_type"]["alias"] == "champion"
    assert info["skin_problem"]["classes"] == ["acne", "pigmentation", "rougeur"]


def test_admin_reload(api_client, monkeypatch):
    assert api_client.post("/admin/reload").json()["reloaded"] is True          # dev sans jeton
    state = api_client.app.state.skinsense
    state.settings.app_env, state.settings.admin_token = "prod", "secret"
    try:
        assert api_client.post("/admin/reload").status_code == 401
        assert api_client.post("/admin/reload", headers={"X-Admin-Token": "secret"}).status_code == 200
    finally:
        state.settings.app_env, state.settings.admin_token = "dev", ""


def test_openapi_documents_all_routes(api_client):
    spec = api_client.get("/openapi.json").json()
    for path in ("/predict", "/predict/{task}", "/health", "/ready", "/model-info", "/feedback", "/metrics"):
        assert path in spec["paths"], path
    assert api_client.get("/docs").status_code == 200
