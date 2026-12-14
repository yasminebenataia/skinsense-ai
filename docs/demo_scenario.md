# Scénario de démonstration live (10 minutes)

Fil conducteur : **ingestion → entraînement → déploiement → prédiction → monitoring**.
Préparation (avant la soutenance) : `docker compose up -d`, un premier `dvc repro` déjà exécuté, les onglets du navigateur ouverts. Tout le scénario peut aussi être rejoué automatiquement avec `bash scripts/demo.sh`.

| Temps | Étape | Commande / écran | Ce que l'on montre |
|---|---|---|---|
| 0:00 | Architecture | `docs/img/architecture.png` | Les 9 étapes et les deux boucles (livraison, apprentissage continu) |
| 1:00 | Versioning | `git log --oneline -3`, `dvc dag`, `cat dvc.lock` | Code dans Git, données dans DVC, pipeline en DAG |
| 2:00 | **Ingestion** | Déposer des images dans `data/incoming/skin_type/oily/`, puis lancer « Run » sur le deployment `manual-ingestion` dans l'UI Prefect | Data gate, `dvc add` et `dvc push` tracés dans Prefect |
| 3:00 | **Entraînement** | Lancer le deployment `weekly-retraining` (ou `python -m src.pipelines.flows training`) | `dvc repro` relance seulement les stages impactés |
| 4:00 | MLflow UI | Expérience `skinsense-skin_type` → *Compare* des 5 runs | Courbes, matrice de confusion, Grad-CAM, tags Git/DVC, puis Registry : alias `challenger` / `champion` |
| 5:00 | **Déploiement** | Dans GitHub Actions : run `CD` → staging → approbation → prod (ou `scripts/deploy.sh prod <tag>`) | Image taguée par SHA, smoke test, même digest de staging à prod |
| 6:00 | **Prédiction** | Swagger `http://localhost:8000/docs` → `POST /predict` avec une photo, puis `/model-info` | Réponse JSON, version servie, lineage (run, commit, hash DVC) |
| 7:00 | **Monitoring** | `make traffic`, puis Grafana | Trafic, latence p95, classes prédites, confiance, accuracy sur retours |
| 8:00 | Drift | `make traffic-drift` puis `python -m src.pipelines.flows drift --tasks skin_type --window 200` | Rapport Evidently HTML, alerte `DataDriftDetected` (Prometheus → Alertmanager), CT déclenché |
| 9:00 | Rollback | `make rollback-model TASK=skin_type` puis `/health` | `@champion` revient à la version précédente sans redémarrage |
| 9:30 | Qualité | Onglet Actions : CI verte (lint, 64 tests, build, Trivy) | Tests unitaires et d'intégration à chaque push |

## Slides suggérées

1. Problème métier et métriques de succès
2. Architecture (schéma)
3. Données et DVC (DAG, remote)
4. Modélisation : 5 architectures, comparaison MLflow (capture de l'UI) et validation croisée
5. Registry et model gate
6. API et Docker (multi-stage ONNX, taille de l'image)
7. Orchestration Prefect (capture de l'UI : flows et planning)
8. CI/CD/CT (capture GitHub Actions, environnements)
9. Monitoring : Grafana, alertes, drift Evidently
10. Résultats (`docs/monitoring_report.md`), limites et suite
