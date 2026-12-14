# SkinSense AI

Assistant cosmétique intelligent : analyse d'une photo du visage (type de peau et caractéristiques visibles : acné, rougeurs, pigmentation), explicabilité avec Grad-CAM et recommandation de produits personnalisée. Le projet est construit comme un **système MLOps de bout en bout** : versioning, pipeline reproductible, tracking, registre, API conteneurisée, orchestration, CI/CD/CT et monitoring.

> Prototype académique (TEK-UP, cours MLOps). Ne constitue pas un diagnostic médical.

![CI](https://github.com/yasminebenataia/skinsense-ai/actions/workflows/ci.yml/badge.svg)

![Architecture](docs/img/architecture.png)

## Problème métier et métriques de succès

| Tâche | Classes | Données |
|---|---|---|
| `skin_type` | dry, normal, oily | Kaggle « Normal / Dry / Oily Skin Type » |
| `skin_problem` | acne, pigmentation, rougeur | Kaggle « Facial Skin » (+ ACNE04 en exploration) |

- **Métrique principale : F1 macro.** Les classes sont déséquilibrées et une classe rare compte autant qu'une fréquente. La sélection se fait sur la validation ; le test n'est lu qu'une fois.
- **Critères de mise en production** (model gate, `params.yaml: quality`) : F1 ≥ 0.70, latence CPU ≤ 1 s, parité PyTorch/ONNX, pas de régression par rapport au modèle en production.
- **Critères de service** : p95 de `/predict` < 1 s, taux d'erreurs 5xx < 5 %, alerte sur drift ou baisse d'accuracy en production.

Résultats actuels (runs MLflow de l'équipe, voir [rapport](docs/monitoring_report.md)) : `skin_type` convnext_tiny, F1 test **0.80** ; `skin_problem` efficientnet_b2, F1 test **0.98**.

## Démarrage rapide

```bash
make setup-cpu                 # ou make setup (GPU CUDA 12.4)
make help                      # toutes les commandes

# Avec les données réelles (remote DVC configuré)
make data repro test up        # dvc pull → dvc repro → lint + tests → pile Docker

# Sans identifiants (démo / correcteur) : pipeline complet sur données synthétiques
bash scripts/build_demo_model.sh && make api        # ou : bash scripts/demo.sh (pile Docker complète)
```

| Interface | URL |
|---|---|
| API (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |
| Grafana | http://localhost:3000 |
| Prometheus / Alertmanager | :9090 / :9093 |

## Structure du dépôt

```
├── .github/workflows/     ci.yml · cd.yml · ct.yml
├── configs/               params.ci.yaml · environments/{dev,staging,prod}.env · prometheus/ · alertmanager/ · grafana/
├── data/                  (DVC) processed/ · raw/ · splits/ · reference/ · incoming/
├── docker/                Dockerfile.api · Dockerfile.train · Dockerfile.mlflow · train-entrypoint.sh
├── docs/                  architecture · guide de déploiement · API · rapport de monitoring · démo · cahier des charges
├── models/                (DVC) <task>/model.pth|onnx|model_meta.json · serving/ (modèle servi)
├── notebooks/             01 exploration · 02 type de peau · 03 problèmes de peau
├── reports/               métriques DVC, matrices de confusion, rapports de drift
├── scripts/               deploy · rollback · smoke_test · demo · setup_dvc_remote · export_openapi …
├── src/
│   ├── data/              dataset (split anti-fuite), validate (data gate), synthetic, check_leakage
│   ├── features/          preprocess (stage DVC), image_stats, preprocessing (serving sans skew)
│   ├── models/            architecture, train, cross_validate, evaluate (ONNX), registry
│   ├── api/               FastAPI : main, model_store (ONNX Runtime), schemas, metrics, logging
│   ├── pipelines/         flows Prefect + planification
│   ├── monitoring/        drift (Evidently), performance, report, simulate_traffic
│   └── utils/             config, lineage (Git/DVC), gradcam
├── tests/                 unit/ (données, features, modèle, registry, drift, config) · integration/ (API, pipeline)
├── dvc.yaml · params.yaml · prefect.yaml · docker-compose*.yml · Makefile · pyproject.toml
```

## Le cycle MLOps en 9 étapes

| # | Étape | Outils | Entrée principale |
|---|---|---|---|
| 1 | Cadrage, environnement, Git | Git, `requirements/`, Makefile | [CONTRIBUTING.md](CONTRIBUTING.md) |
| 2 | Données et versioning | DVC (remote local / MinIO-S3 / GDrive), notebooks EDA | `dvc pull`, `scripts/setup_dvc_remote.sh` |
| 3 | Modèles et tracking | PyTorch + timm, MLflow Tracking + Registry, k-fold | `dvc repro`, `src/models/registry.py` |
| 4 | Pipeline reproductible | `dvc.yaml` + `params.yaml`, `Dockerfile.train`, tests unitaires | `dvc dag` |
| 5 | Inférence | FastAPI + ONNX Runtime, `Dockerfile.api`, OpenAPI | [docs/api.md](docs/api.md) |
| 6 | Orchestration | Prefect 3 (4 flows planifiés) | `python -m src.pipelines.serve` |
| 7 | CI/CD/CT | GitHub Actions, environnements dev/staging/prod | `.github/workflows/` |
| 8 | Déploiement | Docker Compose, registry Docker, rollback | [guide de déploiement](docs/deployment_guide.md) |
| 9 | Monitoring | Logs JSON, Prometheus, Grafana, Alertmanager, Evidently | [rapport](docs/monitoring_report.md) |

Pour la correspondance détaillée exigence par exigence, voir [docs/cahier_des_charges.md](docs/cahier_des_charges.md).

### Pipeline DVC

```
validate@task → preprocess@task → train@task ─→ evaluate@task
                              └→ crossval@task
```
`dvc repro` exécute le tout (`foreach` sur `skin_type` et `skin_problem`). `dvc metrics diff` et `dvc params diff` comparent avec le commit précédent ; `dvc plots show` affiche la comparaison des architectures et les matrices de confusion.

### Registry et promotion

```bash
python -m src.models.registry register --task skin_type   # vN → @challenger (servi en staging)
python -m src.models.registry promote  --task skin_type   # gate : seuils + non-régression → @champion
python -m src.models.registry rollback --task skin_type   # @champion → version précédente
python -m src.models.registry export   --task skin_type --alias champion --out models/serving
```

### CI/CD/CT

- **CI** (`ci.yml`, chaque push / PR) : ruff, validation des configs, tests unitaires (couverture), tests d'intégration, `dvc repro` complet sur données synthétiques, build de l'image, smoke test du conteneur, scan Trivy.
- **CD** (`cd.yml`, `main` et tags) : image taguée par SHA dans GHCR → staging + smoke test → approbation → prod (même digest). Rollback automatique si le smoke test échoue.
- **CT** (`ct.yml`) : nouvelles données (`data/*.dvc`), drift (`repository_dispatch` envoyé par Prefect), lundi 02:00, manuel. Enchaîne `dvc repro`, Registry, gate, puis une PR `dvc.lock`.

### Monitoring

Chaque prédiction est journalisée (JSON) avec les descripteurs de l'image. Prometheus collecte `/metrics` ; Grafana affiche le dashboard provisionné ; 8 règles d'alerte sont routées par Alertmanager. Le flow `drift-monitoring` (quotidien) compare la production à la référence d'entraînement avec **EvidentlyAI** et déclenche le réentraînement en cas de drift. `POST /feedback` alimente l'accuracy réelle en production.

## Tests

```bash
make test          # ruff + 45 tests unitaires + 19 tests d'intégration
```

## Datasets

- Normal / Dry / Oily Skin Type (Kaggle) : type de peau
- ACNE04 (Kaggle) : acné et imperfections (niveaux de sévérité)
- Facial Skin, Acne / Pigmentation / Pores / Wrinkles (Kaggle) : pigmentation et rougeurs uniquement
- MHS BLOOM Neutral Dermacosmetics (GitHub) : catalogue de produits

## Auteurs

- Yasmine Ben Ataia
- Amira May
- Aziz Wesleti

TEK-UP — Cours MLOps (Sonia Gharsalli), 2025–2026.
