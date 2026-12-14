"""SkinSense AI — API de prédiction (FastAPI + ONNX Runtime).

Lancer en local :  uvicorn src.api.main:app --reload --port 8000
Documentation   :  http://localhost:8000/docs (Swagger)  ·  /redoc  ·  /openapi.json
"""
from __future__ import annotations

import io
import logging
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api import metrics as m
from src.api.logging_utils import JsonlWriter, configure_logging
from src.api.model_store import ModelStore
from src.api.schemas import (
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
    Task,
    TaskPrediction,
)
from src.api.settings import Settings, get_settings
from src.features.image_stats import compute_image_stats

logger = logging.getLogger("skinsense.api")
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


class AppState:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = ModelStore(settings.model_dir, settings.task_list)
        self.pred_log = JsonlWriter(settings.prediction_log, "predictions")
        self.feedback_log = JsonlWriter(settings.feedback_log, "feedback")
        self.recent: OrderedDict[str, dict] = OrderedDict()   # request_id -> {task: label} (feedback)
        self.feedback_window: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))

    def remember(self, request_id: str, labels: dict[str, str]) -> None:
        self.recent[request_id] = labels
        while len(self.recent) > 20_000:
            self.recent.popitem(last=False)

    def refresh_model_gauges(self) -> None:
        m.MODEL_INFO.clear()
        for task, model in self.store.models.items():
            m.MODEL_INFO.labels(task, model.version, model.meta.get("arch", "?"), self.settings.app_env).set(1)
        m.MODELS_READY.set(1 if self.store.ready else 0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    state = AppState(settings)
    state.store.load()
    state.refresh_model_gauges()
    app.state.skinsense = state
    logger.info("api_started", extra={"env": settings.app_env, "models": state.store.versions()})
    yield
    logger.info("api_stopped")


TAGS = [
    {"name": "prédiction", "description": "Analyse d'une photo : type de peau et problème visible."},
    {"name": "santé", "description": "Liveness / readiness (Docker HEALTHCHECK, orchestrateur, load balancer)."},
    {"name": "modèles", "description": "Version, métriques et traçabilité (MLflow, Git, DVC) des modèles servis."},
    {"name": "monitoring", "description": "Métriques Prometheus, retours étiquetés, webhook d'alertes."},
    {"name": "administration", "description": "Rechargement à chaud (après déploiement ou rollback)."},
]

app = FastAPI(
    title="SkinSense AI — API de prédiction",
    version="1.0.0",
    description=(
        "Classifie une photo du visage selon deux modèles : **type de peau** (dry / normal / oily) et "
        "**problème visible** (acne / pigmentation / rougeur). Les modèles sont des exports ONNX des "
        "versions du MLflow Model Registry (`@champion` en production, `@challenger` en staging).\n\n"
        "> Prototype académique (TEK-UP) — ne constitue pas un diagnostic médical."
    ),
    openapi_tags=TAGS,
    lifespan=lifespan,
    contact={"name": "Équipe SkinSense AI", "url": "https://github.com/yasminebenataia/skinsense-ai"},
)
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins.split(","),
                   allow_methods=["*"], allow_headers=["*"])


def state(request: Request) -> AppState:
    return request.app.state.skinsense


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        if path != "/metrics":
            m.HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            m.HTTP_LATENCY.labels(path).observe(time.perf_counter() - start)


# --------------------------------------------------------------------------------------- santé
@app.get("/health", response_model=HealthResponse, tags=["santé"], summary="Liveness")
def health(s: AppState = Depends(state)):
    return HealthResponse(status="ok" if s.store.ready else "degraded", env=s.settings.app_env,
                          app_version=s.settings.app_version, models=s.store.versions(), errors=s.store.errors)


@app.get("/ready", tags=["santé"], summary="Readiness (503 tant que les modèles ne sont pas chargés)",
         responses={503: {"model": ErrorResponse}})
def ready(s: AppState = Depends(state)):
    if not s.store.ready:
        raise HTTPException(503, f"Modèles manquants : {sorted(set(s.store.tasks) - set(s.store.models))}")
    return {"ready": True, "models": s.store.versions()}


# ----------------------------------------------------------------------------------- prédiction
async def _read_image(file: UploadFile, settings: Settings) -> Image.Image:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"Type non supporté : {file.content_type}. Attendu : {sorted(ALLOWED_TYPES)}")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Fichier vide")
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Image > {settings.max_upload_mb} Mo")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, "Image illisible ou corrompue") from exc
    if min(image.size) < settings.min_image_side:
        raise HTTPException(400, f"Image trop petite (côté min {settings.min_image_side}px)")
    return image.convert("RGB")


def _run(s: AppState, image: Image.Image, tasks: list[str]) -> PredictionResponse:
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    predictions: dict[str, TaskPrediction] = {}
    for task in tasks:
        try:
            model = s.store.get(task)
        except KeyError as exc:
            m.PREDICTION_ERRORS.labels(task, "model_unavailable").inc()
            raise HTTPException(503, f"Modèle {task} indisponible") from exc
        ti = time.perf_counter()
        try:
            probs = model.predict(image)
        except Exception as exc:  # noqa: BLE001
            m.PREDICTION_ERRORS.labels(task, "inference").inc()
            logger.exception("inference_failed", extra={"task": task, "request_id": request_id})
            raise HTTPException(500, "Erreur d'inférence") from exc
        m.INFERENCE_LATENCY.labels(task).observe(time.perf_counter() - ti)
        idx = int(probs.argmax())
        conf = float(probs[idx])
        low = conf < s.settings.low_confidence
        predictions[task] = TaskPrediction(
            task=task, label=model.classes[idx], confidence=round(conf, 4),
            probabilities={c: round(float(p), 4) for c, p in zip(model.classes, probs)},
            low_confidence=low, model_version=model.version, model_arch=model.meta.get("arch", "?"))
        m.PREDICTIONS.labels(task, model.classes[idx], model.version).inc()
        m.CONFIDENCE.labels(task).observe(conf)
        if low:
            m.LOW_CONFIDENCE.labels(task).inc()
    latency = (time.perf_counter() - t0) * 1000

    features = compute_image_stats(image)
    m.IMAGE_BRIGHTNESS.observe(features["brightness"])
    s.remember(request_id, {t: p.label for t, p in predictions.items()})
    s.pred_log.write({
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "request_id": request_id,
        "env": s.settings.app_env, "latency_ms": round(latency, 2), "features": features,
        "predictions": {t: {"label": p.label, "confidence": p.confidence, "model_version": p.model_version}
                        for t, p in predictions.items()},
    })
    logger.info("prediction", extra={"request_id": request_id, "latency_ms": round(latency, 2),
                                     "labels": {t: p.label for t, p in predictions.items()}})
    return PredictionResponse(request_id=request_id, predictions=predictions, latency_ms=round(latency, 2))


@app.post("/predict", response_model=PredictionResponse, tags=["prédiction"],
          summary="Analyse complète (type de peau + problème)",
          responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                     415: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def predict(file: UploadFile = File(..., description="Photo du visage (JPEG/PNG/WebP)"),
                  tasks: list[Task] | None = Query(None, description="Sous-ensemble de tâches (défaut : toutes)"),
                  s: AppState = Depends(state)):
    image = await _read_image(file, s.settings)
    return _run(s, image, list(tasks) if tasks else s.settings.task_list)


@app.post("/predict/{task}", response_model=PredictionResponse, tags=["prédiction"],
          summary="Analyse pour une seule tâche", responses={400: {"model": ErrorResponse}})
async def predict_task(task: Task, file: UploadFile = File(...), s: AppState = Depends(state)):
    image = await _read_image(file, s.settings)
    return _run(s, image, [task])


# -------------------------------------------------------------------------------------- modèles
@app.get("/model-info", response_model=list[ModelInfo], tags=["modèles"], summary="Modèles servis et lineage")
def model_info(s: AppState = Depends(state)):
    out = []
    for task, model in s.store.models.items():
        meta = model.meta
        out.append(ModelInfo(task=task, version=model.version, arch=meta.get("arch", "?"),
                             classes=model.classes, img_size=int(meta["img_size"]),
                             metrics={k: float(v) for k, v in meta.get("metrics", {}).items()},
                             mlflow_run_id=meta.get("mlflow_run_id"), git_commit=meta.get("git_commit"),
                             dvc_data_version=meta.get("dvc_data_version"), created_at=meta.get("created_at"),
                             alias=model.manifest.get("alias", meta.get("alias"))))
    return out


# ----------------------------------------------------------------------------------- monitoring
@app.get("/metrics", tags=["monitoring"], summary="Métriques Prometheus", response_class=Response)
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/feedback", response_model=FeedbackResponse, tags=["monitoring"],
          summary="Retour étiqueté (vérité terrain) -> accuracy en production")
def feedback(body: FeedbackRequest, s: AppState = Depends(state)):
    model = s.store.models.get(body.task)
    if model is not None and body.true_label not in model.classes:
        raise HTTPException(422, f"Label inconnu pour {body.task} : {model.classes}")
    predicted = s.recent.get(body.request_id, {}).get(body.task)
    correct = None if predicted is None else predicted == body.true_label
    s.feedback_log.write({"ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                          "request_id": body.request_id, "task": body.task, "true_label": body.true_label,
                          "predicted": predicted, "correct": correct})
    live = None
    if correct is not None:
        window = s.feedback_window[body.task]
        window.append(correct)
        live = sum(window) / len(window)
        m.FEEDBACK.labels(body.task, str(correct).lower()).inc()
        m.LIVE_ACCURACY.labels(body.task).set(live)
    return FeedbackResponse(accepted=True, correct=correct, live_accuracy=live)


@app.post("/monitoring/alerts", tags=["monitoring"], summary="Webhook Alertmanager (journalise les alertes)")
async def alert_webhook(request: Request):
    payload = await request.json()
    for alert in payload.get("alerts", []):
        name = alert.get("labels", {}).get("alertname", "unknown")
        status = alert.get("status", "unknown")
        m.ALERTS_RECEIVED.labels(name, status).inc()
        logger.warning("alert_received", extra={"alertname": name, "status": status,
                                                "severity": alert.get("labels", {}).get("severity"),
                                                "summary": alert.get("annotations", {}).get("summary")})
    return {"received": len(payload.get("alerts", []))}


# ------------------------------------------------------------------------------- administration
@app.post("/admin/reload", tags=["administration"], summary="Recharge les modèles depuis MODEL_DIR",
          responses={401: {"model": ErrorResponse}})
def reload_models(x_admin_token: str | None = Header(None), s: AppState = Depends(state)):
    expected = s.settings.admin_token
    if (expected or s.settings.app_env != "dev") and x_admin_token != expected:
        raise HTTPException(401, "Jeton d'administration invalide")
    versions = s.store.load()
    s.refresh_model_gauges()
    return {"reloaded": True, "models": versions, "errors": s.store.errors}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):  # pragma: no cover - filet de sécurité
    logger.exception("unhandled_error", extra={"path": request.url.path})
    return JSONResponse(status_code=500, content={"detail": "Erreur interne"})
