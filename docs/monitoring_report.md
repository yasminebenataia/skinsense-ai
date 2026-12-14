# Rapport de monitoring et de performance — SkinSense AI

_Généré le 2026-12-13 16:06 UTC par `python -m src.monitoring.report`._

> Section 1 (tableaux et graphique) : runs RÉELS de l'équipe (mlflow.db, entraînement GPU sur les datasets Kaggle). « Évaluation finale », sections 2 et 3 : exécution de démonstration du pipeline complet sur données SYNTHÉTIQUES (profil CI) — 150 requêtes normales (40 % avec retour étiqueté) puis 150 requêtes dégradées (images assombries / désaturées) pour illustrer la détection de drift. Régénérer avec `make report` après déploiement sur les vraies données.

## 1. Performance hors-ligne (sélection des modèles)

Source : runs MLflow (`sqlite:////tmp/team-mlflow.db`). Sélection sur le **F1 macro de validation** ; le test n'est lu qu'une fois.

![Comparaison des architectures](img/model_comparison.png)

### skin_type

| arch | val_f1_best | test_accuracy | test_f1_macro | latency_ms_cpu |
|---|---|---|---|---|
| convnext_tiny | 0.881 | 0.819 | 0.803 | 32.125 |
| resnet50 | 0.800 | 0.736 | 0.738 | 43.113 |
| mobilenetv3_large_100 | 0.749 | 0.708 | 0.693 | 10.247 |
| efficientnet_b0 | 0.691 | 0.667 | 0.666 | 20.369 |
| simple_cnn | 0.582 | 0.528 | 0.494 | 28.352 |

Meilleur modèle (validation) : **convnext_tiny** — F1 test 0.803, latence CPU 32.1 ms.

### skin_problem

| arch | val_f1_best | test_accuracy | test_f1_macro | latency_ms_cpu |
|---|---|---|---|---|
| efficientnet_b0 | 0.986 | 0.975 | 0.969 | 15.786 |
| efficientnet_b2 | 0.984 | 0.984 | 0.981 | 22.190 |
| mobilenetv3_large_100 | 0.983 | 0.981 | 0.977 | 9.922 |
| convnext_tiny | 0.982 | 0.981 | 0.976 | 34.434 |
| simple_cnn | 0.886 | 0.882 | 0.859 | 17.997 |

Meilleur modèle (validation) : **efficientnet_b0** — F1 test 0.969, latence CPU 15.8 ms.

### Évaluation finale et validation croisée — skin_type

- Test : accuracy 0.923, F1 macro 0.926 (13 images)
- Parité ONNX : écart max des logits 4.77e-07, accord des prédictions 100% — latence ONNX CPU 31.8 ms

- CV 3-fold (simple_cnn, linear probe) : F1 1.000 ± 0.000

### Évaluation finale et validation croisée — skin_problem

- Test : accuracy 1.000, F1 macro 1.000 (11 images)
- Parité ONNX : écart max des logits 9.54e-07, accord des prédictions 100% — latence ONNX CPU 31.6 ms

- CV 3-fold (simple_cnn, linear probe) : F1 0.936 ± 0.060


## 2. Performance en production

Période : 2026-12-13T16:05:23.836+00:00 → 2026-12-13T16:06:04.892+00:00 — **300** requêtes /predict. Latence p50 104.6 ms · p95 126.9 ms · p99 143.6 ms.

| tâche | n | classes prédites | confiance moy. | incertaines | accuracy (retours) | versions |
|---|---|---|---|---|---|---|
| skin_problem | 300 | pigmentation 100% | 0.610 | 0% | — | 1 |
| skin_type | 300 | dry 63%, oily 20%, normal 16% | 0.828 | 0% | 64.0% (n=125) | 1 |


## 3. Drift des données et des prédictions (EvidentlyAI)

| tâche | statut | n courant | n référence | part en drift | drift | colonnes |
|---|---|---|---|---|---|---|
| skin_type | ok | 150 | 56 | 100% | OUI | brightness, contrast, saturation, sharpness, r_mean, g_mean, b_mean, confidence, prediction |

![p-values du drift](img/drift_pvalues.png)

Rapports interactifs : `reports/monitoring/drift_<task>_features.html` et `drift_<task>_predictions.html`.


## 4. Procédure en cas d'alerte

| Alerte | Action |
|---|---|
| `DataDriftDetected` | Le flow Prefect `drift-monitoring` déclenche le CT (workflow GitHub `ct.yml` ou `training_flow`). Le nouveau modèle passe le model gate avant d'être promu. |
| `LiveAccuracyDrop` / `LowConfidenceSpike` | Comparer au champion précédent dans MLflow ; `make rollback-model TASK=<task>` si la version actuelle régresse. |
| `HighErrorRate` / `SkinSenseAPIDown` | `scripts/rollback.sh image prod` (image précédente), puis analyse des logs JSON (`docker compose logs api`). |
