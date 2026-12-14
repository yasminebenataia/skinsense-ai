from app.services.inference import models_status
from app.services.metrics import record_request, snapshot


def test_health_exposes_operational_metrics(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert {"status", "models", "metrics"} <= body.keys()
    assert {"requests", "errors", "average_latency_ms"} <= body["metrics"].keys()


def test_ready_requires_model_artifacts(client):
    response = client.get("/ready")
    status = models_status()
    if status["skin_type_file"] and status["skin_problem_file"]:
        assert response.status_code == 200
    else:
        assert response.status_code == 503


def test_metrics_record_latency_and_errors():
    before = snapshot()
    record_request(3.5, error=True)
    after = snapshot()
    assert after["requests"] == before["requests"] + 1
    assert after["errors"] == before["errors"] + 1
    assert after["average_latency_ms"] >= 0
