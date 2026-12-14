#!/usr/bin/env bash
# Démonstration de bout en bout (≈ 10 min) :
#   ingestion -> entraînement (DVC + MLflow) -> Registry/gate -> déploiement -> prédiction -> monitoring/drift -> CT
# Prérequis : Docker + environnement Python du projet (make setup-cpu). Aucun identifiant requis :
# si les vraies données ne sont pas présentes, un jeu SYNTHÉTIQUE est utilisé (signalé).
set -euo pipefail
cd "$(dirname "$0")/.."
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
export MLFLOW_TRACKING_URI=http://localhost:5000
export PREFECT_API_URL=http://localhost:4200/api
export PUSHGATEWAY_URL=http://localhost:9091
export API_URL=http://localhost:8000
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true

step "1. Pile MLOps : PostgreSQL, MLflow, Prefect, API, Prometheus, Alertmanager, Grafana, registry"
docker compose up -d --build db mlflow prefect-server prometheus alertmanager pushgateway grafana registry
for svc in "localhost:5000/health" "localhost:4200/api/health"; do
  until curl -sf "http://$svc" >/dev/null; do sleep 2; done
done

step "2. Ingestion des données"
if [ ! -d data/processed ] || [ -z "$(ls -A data/processed 2>/dev/null)" ]; then
  echo "Données réelles absentes (dvc pull impossible ?) -> jeu SYNTHÉTIQUE + profil CI"
  python -m src.data.synthetic --out /tmp/skinsense-synth --per-class 30
  mkdir -p data/processed "data/raw/Facial Skin"
  cp -r /tmp/skinsense-synth/skin_type data/processed/
  cp -r /tmp/skinsense-synth/skin_problem "data/raw/Facial Skin/"
  git stash push params.yaml -m "demo" >/dev/null 2>&1 || true
  python scripts/apply_params_override.py configs/params.ci.yaml
fi
python -m src.data.synthetic --out /tmp/skinsense-incoming --per-class 4 --seed 7 >/dev/null
mkdir -p data/incoming && cp -r /tmp/skinsense-incoming/skin_type data/incoming/
python -m src.pipelines.flows ingestion --tasks skin_type

step "3. Entraînement orchestré (Prefect) : validate -> dvc repro -> MLflow Registry -> model gate"
python -m src.pipelines.flows training --api-url "$API_URL" || true
python -m src.models.registry status --task skin_type

step "4. Build de l'image API (modèle @champion embarqué) et push dans le registry privé"
for t in skin_type skin_problem; do python -m src.models.registry export --task "$t" --alias champion --out models/serving; done
TAG="demo-$(date +%H%M%S)"
docker build -f docker/Dockerfile.api -t "localhost:5001/skinsense-api:${TAG}" --build-arg GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo dev)" .
docker push "localhost:5001/skinsense-api:${TAG}"
API_TAG="$TAG" docker compose up -d api
scripts/smoke_test.sh "$API_URL" 90

step "5. Prédictions (trafic normal + retours étiquetés)"
python -m src.monitoring.simulate_traffic --url "$API_URL" --n 120 --feedback-rate 0.3
mkdir -p logs && docker compose cp api:/app/logs/predictions.jsonl logs/predictions.jsonl
python -m src.monitoring.drift --task skin_type --window 120 --push   # attendu : pas de drift

step "6. Monitoring : trafic dégradé -> drift Evidently -> Pushgateway -> alerte -> CT"
python -m src.monitoring.simulate_traffic --url "$API_URL" --n 120 --shift 0.45
docker compose cp api:/app/logs/predictions.jsonl logs/predictions.jsonl
docker compose cp api:/app/logs/feedback.jsonl logs/feedback.jsonl || true
python -m src.pipelines.flows drift --tasks skin_type --window 120 --no-retrain   # attendu : drift
python -m src.monitoring.report

cat <<TXT

Démo prête :
  API (Swagger)   http://localhost:8000/docs
  MLflow UI       http://localhost:5000      (expériences, comparaison des runs, Model Registry)
  Prefect UI      http://localhost:4200      (flows ingestion / training-pipeline / drift-monitoring)
  Grafana         http://localhost:3000      (admin / admin)  — dashboard « SkinSense AI »
  Prometheus      http://localhost:9090/alerts   ·   Alertmanager http://localhost:9093
  Rapports drift  reports/monitoring/*.html  ·  Rapport docs/monitoring_report.md
  Rollback        make rollback-model TASK=skin_type   ·   scripts/rollback.sh image prod
TXT
