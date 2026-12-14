# Architecture du système

![Architecture MLOps](img/architecture.png)

Source du schéma : [`architecture.dot`](architecture.dot) (`dot -Tpng docs/architecture.dot -o docs/img/architecture.png`).

## Vue d'ensemble (Mermaid)

```mermaid
flowchart LR
  subgraph V[Versioning]
    G[Git / GitHub] --- D[(DVC remote)]
  end
  subgraph P[Pipeline DVC]
    VA[validate] --> PR[preprocess] --> TR[train] --> EV[evaluate]
    PR --> CV[crossval]
  end
  subgraph M[MLflow]
    TK[Tracking] --> RG[Registry<br/>challenger → champion]
  end
  subgraph O[Orchestration / CI-CD-CT]
    PF[Prefect flows]
    GH[GitHub Actions]
  end
  subgraph S[Serving]
    DR[(Docker registry)] --> STG[API staging] --> PRD[API prod<br/>FastAPI + ONNX]
  end
  subgraph MO[Monitoring]
    LG[logs JSONL] --> EVI[Evidently] --> PG[Pushgateway] --> PM[Prometheus] --> GF[Grafana]
    PM --> AM[Alertmanager]
  end
  D --> VA
  TR & CV & EV --> TK
  PF -->|dvc repro| VA
  GH -->|CT| VA
  RG -->|export @champion| GH --> DR
  PRD --> LG
  PRD -->|/metrics| PM
  EVI -->|drift ⇒ réentraînement| PF
  RG -.->|rollback + /admin/reload| PRD
```

## Composants et choix techniques

| Brique | Choix | Pourquoi |
|---|---|---|
| Versioning code | Git (main / develop / feature/*) | Voir [CONTRIBUTING.md](../CONTRIBUTING.md) |
| Versioning données & artefacts | DVC, remote local par défaut, MinIO (S3) ou GDrive | Données de plusieurs centaines de Mo hors de Git ; `dvc.lock` relie chaque modèle aux hash des données |
| Pipeline | `dvc.yaml` (5 stages × 2 tâches via `foreach`) + `params.yaml` | `dvc repro` ne relance que ce qui a changé |
| Expériences | MLflow Tracking (params, métriques par epoch, courbes, matrice de confusion, Grad-CAM, `log_input`, tags Git/DVC) | Comparaison des 5 architectures dans l'UI |
| Registre | MLflow Model Registry, alias `challenger` / `champion` (MLflow ≥ 2.9) | Les stages sont dépréciés ; le rollback consiste à déplacer un alias |
| Sélection | F1 macro de validation + validation croisée k-fold (linear probe) | Le test n'est lu qu'une fois, au stage `evaluate` |
| Serving | FastAPI + **ONNX Runtime** (pas de PyTorch dans l'image) | Image environ 10 fois plus légère, parité numérique vérifiée au stage `evaluate` |
| Prétraitement | `src/features/preprocessing.py` (numpy), testé contre torchvision | Pas d'écart entre entraînement et service (*training/serving skew*) |
| Conteneurs | `Dockerfile.api` (multi-stage, non-root, HEALTHCHECK), `Dockerfile.train` (CPU/GPU), `Dockerfile.mlflow` | Séparation entraînement / inférence |
| Orchestration | Prefect 3 (`serve()` ou work pool + worker) | Python natif, DAG dynamiques, retries/hooks |
| CI/CD/CT | GitHub Actions `ci.yml`, `cd.yml`, `ct.yml` | Déploiement staging → prod avec approbation, CT sur nouvelles données / drift / planning |
| Monitoring | Logs JSON + Prometheus + Grafana + Alertmanager + EvidentlyAI | Santé du service et santé du modèle |

## Les deux boucles

1. **Boucle de livraison** : commit → CI → image taguée par SHA → staging (`@challenger`) → smoke test → approbation → prod (`@champion`). Si le smoke test échoue, `scripts/deploy.sh` redéploie automatiquement le tag précédent.
2. **Boucle d'apprentissage continu** : l'API journalise chaque prédiction (features d'image + classe + confiance). Le flow `drift-monitoring` compare ces données à la référence d'entraînement avec Evidently et pousse les métriques au Pushgateway, ce qui déclenche l'alerte `DataDriftDetected`. Si un drift est détecté, le CT est déclenché (GitHub `repository_dispatch` ou `training_flow`). Le nouveau modèle passe le *model gate* : il doit être au-dessus du seuil et ne pas régresser par rapport au champion. Il est ensuite exporté et l'API le recharge à chaud.

## Traçabilité d'un modèle en production

`/model-info` → `mlflow_run_id`, `git_commit`, `dvc_data_version`, `version` du Registry. Le run MLflow contient en plus `params.yaml`, `dvc.lock`, les splits utilisés et le dataset d'entraînement (`mlflow.log_input`). Le tag de l'image Docker est le SHA du commit.
