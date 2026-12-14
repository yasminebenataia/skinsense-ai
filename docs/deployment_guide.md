# Guide de déploiement pas à pas

Ce guide part d'une machine vide et va jusqu'à une API en production monitorée, avec rollback.

## 0. Prérequis

| Outil | Version testée |
|---|---|
| Python | 3.12 (3.11 à 3.13 OK) |
| Docker + Docker Compose v2 | Docker 24 ou plus |
| Git | 2.40 ou plus |
| GPU (facultatif) | CUDA 12.4 pour l'entraînement complet |

## 1. Récupérer le projet et l'environnement

```bash
git clone https://github.com/yasminebenataia/skinsense-ai.git && cd skinsense-ai
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
make setup        # GPU CUDA 12.4   (ou)   make setup-cpu
cp .env.example .env   # puis changer les mots de passe et ADMIN_TOKEN
```

## 2. Données (DVC)

```bash
scripts/setup_dvc_remote.sh local          # ou : minio | s3 s3://bucket/skinsense | gdrive gdrive://<id>
dvc pull                                    # récupère data/ (+ modèles si déjà poussés)
```

Pour une première mise en place sans les données :
```bash
dvc add data/processed "data/raw"          # crée data/processed.dvc, data/raw.dvc
git add data/*.dvc .gitignore && git commit -m "data: versionner les datasets"
dvc push
```

Sans accès aux données (démo ou correcteur), `make demo-data` puis `bash scripts/build_demo_model.sh` utilisent un jeu **synthétique**.

## 3. Lancer la pile MLOps

```bash
docker compose up -d
```

| Service | URL |
|---|---|
| API (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |
| Grafana | http://localhost:3000 (admin / mot de passe du `.env`) |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Registry Docker | localhost:5001 |

## 4. Entraîner, suivre, enregistrer

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
dvc repro                                         # validate → preprocess → train/crossval → evaluate
dvc metrics show ; dvc plots show                 # métriques et comparaison
python -m src.models.registry register --task skin_type     # → vN @challenger
python -m src.models.registry promote  --task skin_type     # model gate → @champion
```

Le même enchaînement est orchestré par Prefect : `python -m src.pipelines.flows training`.
Dans Docker : `docker compose --profile train run --rm trainer`.

## 5. Construire et publier l'image d'inférence

```bash
for t in skin_type skin_problem; do
  python -m src.models.registry export --task $t --alias champion --out models/serving
done
TAG=$(git rev-parse --short HEAD)
docker build -f docker/Dockerfile.api -t localhost:5001/skinsense-api:$TAG --build-arg GIT_SHA=$TAG .
docker push localhost:5001/skinsense-api:$TAG
```

## 6. Déployer : staging puis production

```bash
scripts/deploy.sh staging $TAG     # :8001, smoke test, rollback auto si échec
scripts/deploy.sh prod $TAG        # :8000, ADMIN_TOKEN obligatoire
```

`scripts/deploy.sh` mémorise les tags courant et précédent dans `.deploy/<env>.{current,previous}`. Si `DEPLOY_SSH_HOST` est défini, le même script s'exécute sur le serveur distant via SSH.

### Par la CI/CD (GitHub Actions)

1. **Settings → Environments** : créer `staging` et `production`. Pour `production`, ajouter des *Required reviewers* : c'est l'approbation manuelle.
2. **Secrets** (tous facultatifs, avec repli automatique) :

| Secret | Rôle |
|---|---|
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Registry pour l'export du champion |
| `DVC_ACCESS_KEY_ID`, `DVC_SECRET_ACCESS_KEY` | Remote DVC S3 / MinIO |
| `DEPLOY_SSH_HOST` | Hôte de déploiement (`user@host`), sinon déploiement éphémère sur le runner |
| `ADMIN_TOKEN` | Jeton de `/admin/reload` |

3. **Variables** (facultatives) : `DEPLOY_RUNNER`, `TRAIN_RUNNER` (runner self-hosted GPU), `MIN_MODEL_F1`, `STAGING_URL`, `PROD_URL`.
4. Un push sur `main` enchaîne `ci.yml` → build/push GHCR (`sha-xxxxxxx`) → staging → approbation → prod (même digest, re-tagué `prod`). Un tag `vX.Y.Z` ajoute un tag sémantique.

## 7. Orchestration planifiée

```bash
docker compose --profile pipeline up -d prefect-worker
# ou en local : python -m src.pipelines.serve
# ou avec work pool : prefect work-pool create --type process skinsense-pool && prefect deploy --all && prefect worker start --pool skinsense-pool
```

| Deployment | Planning |
|---|---|
| `daily-drift-check` | 02:00 tous les jours |
| `ct-new-data` | toutes les 6 h |
| `weekly-retraining` | lundi 03:00 |
| `manual-ingestion` | à la demande |

## 8. Monitoring

- Grafana : dashboard « SkinSense AI — Production & Monitoring ML » (provisionné automatiquement).
- Alertes (`configs/prometheus/alert_rules.yml`) : `SkinSenseAPIDown`, `ModelsNotReady`, `HighErrorRate`, `HighPredictionLatencyP95`, `DataDriftDetected`, `LowConfidenceSpike`, `LiveAccuracyDrop`, `DriftCheckStale`. Elles sont routées par Alertmanager vers le webhook de l'API ; on peut y ajouter Slack ou e-mail.
- Drift à la demande : `make drift TASK=skin_type`. Les rapports HTML sont écrits dans `reports/monitoring/`.
- Rapport consolidé : `make report` → `docs/monitoring_report.md`.

## 9. Stratégie de rollback {#rollback}

| Situation | Commande | Effet |
|---|---|---|
| Nouvelle **image** défaillante (erreurs 5xx, API down) | `scripts/rollback.sh image prod` | Redéploie le tag précédent (`.deploy/prod.previous`) avec smoke test |
| Nouveau **modèle** qui régresse (accuracy, drift) | `make rollback-model TASK=skin_type [VERSION=3]` | Repointe `@champion` vers la version précédente (tag `previous_champion`), ré-exporte, puis `/admin/reload` sans redémarrage |
| Smoke test KO pendant un déploiement | automatique | `scripts/deploy.sh` revient seul au tag précédent |

Aucune version n'est supprimée, ni dans le Registry ni dans le registry Docker. Chaque rollback est tracé dans les tags MLflow (`rollback_reason`, `rollback_at`).

## 10. Procédure de réentraînement et de mise à jour du modèle

1. **Déclencheurs** : nouvelles images dans `data/incoming/<task>/<classe>/` (flow `continuous-training`, seuil de 20), alerte de drift (flow `drift-monitoring`), planning hebdomadaire, ou manuel (`workflow_dispatch` de `ct.yml`).
2. **Data gate** : `validate` refuse les images illisibles, trop petites ou des classes sous-représentées.
3. `dvc repro` : seules les étapes impactées sont relancées. Tout est tracé dans MLflow.
4. **Model gate** (`registry promote`) : F1 ≥ `quality.min_f1`, latence ≤ `quality.max_latency_ms`, parité ONNX, et F1 ≥ F1 du champion + `registry.min_gain`.
5. Si le gate est passé : `@champion` est déplacé, l'artefact est exporté et l'API rechargée. En CI, une PR avec le nouveau `dvc.lock` déclenche le CD à la fusion.
6. Si le gate refuse : le champion reste en place et le candidat reste `@challenger` pour analyse en staging.

## Dépannage

| Symptôme | Piste |
|---|---|
| `/ready` = 503 | `models/serving/<task>/` vide → `registry export` ou `export-local` |
| `dvc repro` : « Parameters … missing » | `params.yaml` incomplet ; comparer avec la version Git |
| MLflow refuse la connexion depuis un conteneur | Le serveur doit tourner avec `--allowed-hosts '*'` (déjà dans `Dockerfile.mlflow`) |
| Drift « insufficient_data » | Moins de `monitoring.min_samples` prédictions dans la fenêtre |
