# SkinSense AI — commandes du projet. `make help` pour la liste.
# Reproductibilité « une seule commande » :
#   make all        -> installe, récupère les données (dvc pull), rejoue le pipeline, teste, lance la pile
#   make demo-all   -> idem sur données synthétiques, sans aucun identifiant (démo / correcteur)
SHELL := /bin/bash
PY ?= python
TASK ?= skin_type
API_URL ?= http://localhost:8000
export MLFLOW_DISABLE_TELEMETRY=true
export DO_NOT_TRACK=true
export PYTHONHASHSEED=42

.PHONY: help setup setup-cpu data repro metrics cv lint format test test-unit test-integration \
        api docker-build up down logs register promote export-model rollback-model rollback-image \
        prefect-server flows drift traffic traffic-drift report openapi demo-data demo-all all clean

help:  ## Affiche cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ------------------------------------------------------------------ environnement
setup:  ## Environnement complet (GPU CUDA 12.4)
	$(PY) -m pip install -r requirements.txt
setup-cpu:  ## Environnement CPU (CI, portable)
	$(PY) -m pip install -r requirements/torch-cpu.txt && $(PY) -m pip install -r requirements/dev.txt

# ------------------------------------------------------------------ données & pipeline
data:  ## Récupère les données versionnées (DVC remote)
	dvc pull
repro:  ## Rejoue le pipeline DVC (validate -> preprocess -> train/crossval -> evaluate)
	dvc repro
metrics:  ## Compare métriques et paramètres avec le commit précédent
	dvc metrics diff HEAD~1 || dvc metrics show
	dvc params diff HEAD~1 || true
cv:  ## Validation croisée seule
	dvc repro crossval@$(TASK)

# ------------------------------------------------------------------ qualité
lint:  ## Lint (ruff)
	ruff check src tests scripts
format:  ## Formatage automatique
	ruff check --fix src tests scripts
test-unit:  ## Tests unitaires
	pytest tests/unit -q --cov=src --cov-report=term-missing:skip-covered
test-integration:  ## Tests d'intégration (API, pipeline smoke)
	pytest tests/integration -q
test: lint test-unit test-integration  ## Lint + tous les tests

# ------------------------------------------------------------------ registry MLflow
register:  ## Enregistre le meilleur modèle (@challenger)
	$(PY) -m src.models.registry register --task $(TASK)
promote:  ## Model gate : @challenger -> @champion
	$(PY) -m src.models.registry promote --task $(TASK)
export-model:  ## Exporte @champion vers models/serving
	$(PY) -m src.models.registry export --task $(TASK) --alias champion --out models/serving
rollback-model:  ## Rollback du modèle (@champion -> version précédente) + rechargement API
	scripts/rollback.sh model $(TASK) $(VERSION)
rollback-image:  ## Rollback de l'image déployée : make rollback-image ENV=prod
	scripts/rollback.sh image $(ENV) $(TAG)

# ------------------------------------------------------------------ service
api:  ## API en local (rechargement auto)
	uvicorn src.api.main:app --reload --port 8000
docker-build:  ## Construit les images API / entraînement / MLflow
	docker compose build api mlflow && docker compose --profile train build trainer
up:  ## Démarre la pile (API, MLflow, Prefect, Prometheus, Grafana, Alertmanager, registry)
	docker compose up -d
down:  ## Arrête la pile
	docker compose --profile pipeline --profile train --profile storage down
logs:  ## Logs de l'API
	docker compose logs -f api

# ------------------------------------------------------------------ orchestration & monitoring
prefect-server:  ## Serveur Prefect local (UI :4200)
	prefect server start
flows:  ## Enregistre et exécute les flows planifiés (drift, CT, réentraînement)
	$(PY) -m src.pipelines.serve
drift:  ## Calcul du drift (Evidently) + push Prometheus
	$(PY) -m src.monitoring.drift --task $(TASK) --push
traffic:  ## Envoie 200 requêtes à l'API (dont 30 % avec retour étiqueté)
	$(PY) -m src.monitoring.simulate_traffic --url $(API_URL) --n 200 --feedback-rate 0.3
traffic-drift:  ## Trafic avec images dégradées (simulation de drift)
	$(PY) -m src.monitoring.simulate_traffic --url $(API_URL) --n 200 --shift 0.4
report:  ## Rapport de monitoring et de performance (docs/monitoring_report.md)
	$(PY) -m src.monitoring.report
openapi:  ## Exporte la spécification OpenAPI (docs/openapi.json)
	$(PY) scripts/export_openapi.py docs/openapi.json

# ------------------------------------------------------------------ bout en bout
demo-data:  ## Génère un jeu synthétique dans data/ (sans identifiants)
	$(PY) -m src.data.synthetic --out data/sample --per-class 30
demo-all:  ## Démo complète hors-ligne : pipeline synthétique + pile Docker + trafic + drift
	bash scripts/demo.sh
all: setup data repro test up  ## Reproduit tout depuis zéro (données réelles)

clean:  ## Supprime les sorties locales régénérables
	rm -rf logs reports/monitoring .pytest_cache .ruff_cache htmlcov .coverage
