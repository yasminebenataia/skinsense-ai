# Correspondance avec le cahier des charges

Chaque exigence du cahier des charges, avec l'endroit où elle est implémentée et la commande qui la démontre.

## 1. Cadrage et préparation
| Exigence | Implémentation |
|---|---|
| Problème métier et métriques de succès | README (§ Problème) : F1 macro (classes déséquilibrées), seuil de release `quality.min_f1 = 0.70`, latence < 1 s |
| Collecte et inventaire des données | `notebooks/01-exploration-datasets-deep.ipynb`, `src/data/collect_extra_images_*.py`, `reports/<task>/preprocess.json` |
| Environnement de développement | `requirements/` (versions figées), `pyproject.toml`, `Makefile` (`make setup`, `setup-cpu`) |
| Repo Git structuré (branches, .gitignore, README, src/data/models/tests) | `CONTRIBUTING.md` (branches), `.gitignore`, `.dockerignore`, `src/`, `tests/`, `configs/`, `notebooks/`, `data/`, `models/` |

## 2. Exploration et versioning des données
| Exigence | Implémentation |
|---|---|
| EDA | `notebooks/01…03` (qualité photo, doublons, teints, fuites) |
| Feature engineering reproductible | `src/features/` : `preprocess.py` (stage DVC), `image_stats.py`, `preprocessing.py` (identique à l'entraînement, testé) |
| DVC | `.dvc/config`, `dvc.yaml`, `dvc.lock`, `src/data/check_leakage.py` |
| Remote DVC (S3, GCS, local…) | remotes `local` et `minio` (S3), `scripts/setup_dvc_remote.sh` (local / minio / s3 / gdrive), service `minio` du compose |
| Notebooks versionnés | `notebooks/` (Git) |

## 3. Développement du modèle et tracking
| Exigence | Implémentation |
|---|---|
| Baselines | `simple_cnn` from scratch, puis 4 backbones timm (`params.yaml: archs`) |
| MLflow tracking et comparaison des runs | `src/models/train.py` : params, métriques par epoch, courbes, matrice de confusion, Grad-CAM, tags Git/DVC, `log_input`, `dvc.lock` |
| Model Registry : enregistrement, staging, promotion | `src/models/registry.py` : `register` (@challenger) → `promote` (model gate → @champion) → `rollback` → `export` |
| Métriques et validation croisée | F1 macro, précision, rappel, F1 par classe (`evaluate.py`) ; k-fold stratifié (`cross_validate.py`, stage `crossval`) |

## 4. Pipeline de formation reproductible
| Exigence | Implémentation |
|---|---|
| `dvc.yaml` preprocessing → entraînement → évaluation | stages `validate → preprocess → train / crossval → evaluate` (× 2 tâches, `foreach`) |
| `params.yaml` | Tous les hyperparamètres, seuils, alias, monitoring |
| Dockerfile d'entraînement | `docker/Dockerfile.train` (CPU, ou GPU via `BASE_IMAGE`) + `train-entrypoint.sh` (dvc pull) |
| Tests unitaires (données, features, modèle) | `tests/unit/test_data.py`, `test_features.py`, `test_model.py`, `test_registry.py`, `test_drift.py`, `test_config.py` |

## 5. Pipeline d'inférence et API
| Exigence | Implémentation |
|---|---|
| API FastAPI | `src/api/main.py` : `/predict`, `/predict/{task}`, `/health`, `/ready`, `/model-info`, `/feedback`, `/metrics`, `/admin/reload` |
| Dockerfile d'inférence optimisé | `docker/Dockerfile.api` : multi-stage, ONNX Runtime sans torch, non-root, HEALTHCHECK |
| Tests d'intégration (endpoints, payload, latence) | `tests/integration/test_api.py`, `test_pipeline.py` |
| Swagger / OpenAPI | `/docs`, `/redoc`, `docs/openapi.json`, `docs/api.md` |

## 6. Orchestration
| Exigence | Implémentation |
|---|---|
| Prefect : scheduling et monitoring | `src/pipelines/flows.py`, `serve.py`, `prefect.yaml` (work pool), service `prefect-server` (UI :4200) |
| Flows (réentraînement périodique, ingestion) | `ingestion`, `training-pipeline` (hebdomadaire), `continuous-training` (6 h), `drift-monitoring` (quotidien) |
| Dépendances et erreurs | data gate et model gate, retries avec backoff exponentiel + jitter (tâches réseau uniquement), timeouts, cache `INPUTS`, hook `on_failure`, tâches idempotentes |

## 7. CI/CD/CT
| Exigence | Implémentation |
|---|---|
| GitHub Actions | `.github/workflows/ci.yml`, `cd.yml`, `ct.yml` (validés avec actionlint) |
| CI : lint, tests unitaires et d'intégration à chaque push | `ci.yml` : ruff, validation des configs, pytest unit + integration, `dvc repro` complet (données synthétiques), build Docker, smoke test, scan Trivy |
| CD : build Docker, staging puis prod | `cd.yml` : push GHCR (tag SHA), `deploy.sh staging`, approbation, `deploy.sh prod` (même digest) |
| CT : nouvelles données ou dégradation des métriques | `ct.yml` (push `data/*.dvc`, `repository_dispatch: retrain` envoyé par le flow de drift, planning, manuel) ; `continuous_training_flow` côté Prefect |
| Environnements dev / staging / prod | `configs/environments/*.env`, `docker-compose.staging.yml`, `docker-compose.prod.yml`, GitHub Environments |

## 8. Déploiement
| Exigence | Implémentation |
|---|---|
| Cloud ou infrastructure locale | `docker compose` local ; hôte distant via `DEPLOY_SSH_HOST` (`scripts/deploy.sh`) |
| Registry Docker | Service `registry` (localhost:5001) + GHCR dans `cd.yml` |
| Stratégie de rollback | Image (`scripts/rollback.sh image`), modèle (`registry rollback` + `/admin/reload`), automatique si le smoke test échoue — voir `deployment_guide.md#rollback` |

## 9. Monitoring et maintenance
| Exigence | Implémentation |
|---|---|
| Logging structuré des prédictions et des erreurs | `src/api/logging_utils.py` : logs JSON sur stdout + `predictions.jsonl` / `feedback.jsonl` |
| Métriques de performance en production | `/metrics` (latence, classes, confiance, erreurs, accuracy sur feedback), `src/monitoring/performance.py` |
| Drift des données et des prédictions | `src/monitoring/drift.py` (EvidentlyAI, repli scipy) → rapports HTML + Pushgateway |
| Alertes Prometheus + Grafana | `configs/prometheus/alert_rules.yml` (8 règles), Alertmanager, dashboard Grafana provisionné |
| Procédure de réentraînement et de mise à jour | `docs/deployment_guide.md` § 10, flows Prefect, `ct.yml` |

## Livrables
| Livrable | Où |
|---|---|
| Repository structuré et documenté | Ce dépôt, `README.md` |
| Pipeline MLOps complet | DVC + MLflow + Prefect + API + CI/CD/CT + monitoring |
| Schéma d'architecture | `docs/architecture.md`, `docs/img/architecture.png` |
| Guide de déploiement | `docs/deployment_guide.md` |
| Documentation de l'API | `docs/api.md`, `docs/openapi.json`, `/docs` |
| Rapport de monitoring et de performance | `docs/monitoring_report.md` (`make report`) |
| Démonstration live | `docs/demo_scenario.md`, `scripts/demo.sh` |
