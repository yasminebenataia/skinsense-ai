"""Métriques Prometheus exposées sur /metrics (scrapées par Prometheus, affichées dans Grafana)."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter("skinsense_http_requests_total", "Requêtes HTTP", ["method", "route", "status"])
HTTP_LATENCY = Histogram("skinsense_http_request_duration_seconds", "Latence HTTP", ["route"],
                         buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
PREDICTIONS = Counter("skinsense_predictions_total", "Prédictions par classe",
                      ["task", "predicted_class", "model_version"])
PREDICTION_ERRORS = Counter("skinsense_prediction_errors_total", "Erreurs de prédiction", ["task", "kind"])
INFERENCE_LATENCY = Histogram("skinsense_inference_duration_seconds", "Latence d'inférence du modèle",
                              ["task"], buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
CONFIDENCE = Histogram("skinsense_prediction_confidence", "Confiance (probabilité max)", ["task"],
                       buckets=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
LOW_CONFIDENCE = Counter("skinsense_low_confidence_total", "Prédictions sous le seuil de confiance", ["task"])
IMAGE_BRIGHTNESS = Histogram("skinsense_input_brightness", "Luminosité moyenne des images reçues",
                             buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
MODEL_INFO = Gauge("skinsense_model_info", "Version du modèle servi (valeur 1)",
                   ["task", "version", "arch", "env"])
MODELS_READY = Gauge("skinsense_models_ready", "1 si tous les modèles sont chargés")
FEEDBACK = Counter("skinsense_feedback_total", "Retours étiquetés", ["task", "correct"])
LIVE_ACCURACY = Gauge("skinsense_live_accuracy", "Accuracy glissante sur les retours étiquetés", ["task"])
ALERTS_RECEIVED = Counter("skinsense_alerts_received_total", "Alertes reçues d'Alertmanager",
                          ["alertname", "status"])
