# Documentation de l'API de prédiction

- Swagger UI interactif : `http://localhost:8000/docs`, ReDoc : `/redoc`
- Spécification OpenAPI exportée : [`openapi.json`](openapi.json) (`make openapi`)
- Implémentation : `src/api/` (FastAPI + ONNX Runtime)

## Endpoints

| Méthode | Route | Rôle | Codes |
|---|---|---|---|
| GET | `/health` | Liveness : statut, environnement, versions servies | 200 |
| GET | `/ready` | Readiness : 503 tant que les deux modèles ne sont pas chargés | 200, 503 |
| POST | `/predict` | Analyse complète (type de peau + problème). `multipart/form-data`, champ `file`. Paramètre facultatif `tasks` | 200, 400, 413, 415, 422, 503 |
| POST | `/predict/{task}` | Une seule tâche (`skin_type` ou `skin_problem`) | idem |
| GET | `/model-info` | Version, architecture, classes, métriques et lineage (run MLflow, commit Git, hash DVC) | 200 |
| GET | `/metrics` | Métriques Prometheus | 200 |
| POST | `/feedback` | Vérité terrain pour une prédiction, qui met à jour l'accuracy en production | 200, 422 |
| POST | `/monitoring/alerts` | Webhook Alertmanager (journalisation des alertes) | 200 |
| POST | `/admin/reload` | Rechargement à chaud des modèles (après déploiement ou rollback). En-tête `X-Admin-Token` obligatoire hors `dev` | 200, 401 |

## Exemples

```bash
curl -X POST http://localhost:8000/predict -F "file=@visage.jpg;type=image/jpeg"
```

```json
{
  "request_id": "9f1c2b4e-3a77-4b7e-9d3a-0c2f5d6e7a81",
  "predictions": {
    "skin_type":    {"task": "skin_type", "label": "oily", "confidence": 0.87,
                     "probabilities": {"dry": 0.05, "normal": 0.08, "oily": 0.87},
                     "low_confidence": false, "model_version": "4", "model_arch": "convnext_tiny"},
    "skin_problem": {"task": "skin_problem", "label": "acne", "confidence": 0.93,
                     "probabilities": {"acne": 0.93, "pigmentation": 0.04, "rougeur": 0.03},
                     "low_confidence": false, "model_version": "2", "model_arch": "efficientnet_b2"}
  },
  "latency_ms": 41.7,
  "disclaimer": "Prototype académique : ne constitue pas un diagnostic médical."
}
```

```bash
# Retour étiqueté (accuracy en production)
curl -X POST http://localhost:8000/feedback -H "Content-Type: application/json" \
     -d '{"request_id": "9f1c2b4e-...", "task": "skin_type", "true_label": "dry"}'

# Rechargement après rollback
curl -X POST http://localhost:8000/admin/reload -H "X-Admin-Token: $ADMIN_TOKEN"
```

## Validation des entrées

| Cas | Code |
|---|---|
| Type MIME différent de JPEG, PNG, WebP ou BMP | 415 |
| Fichier vide, illisible ou corrompu, ou côté inférieur à 32 px | 400 |
| Fichier de plus de `MAX_UPLOAD_MB` (8 Mo par défaut) | 413 |
| Champ `file` absent, tâche inconnue, label de feedback inconnu | 422 |
| Modèle non chargé | 503 |

## Configuration (variables d'environnement)

`APP_ENV`, `MODEL_DIR`, `TASKS`, `LOG_LEVEL`, `PREDICTION_LOG`, `FEEDBACK_LOG`, `MAX_UPLOAD_MB`, `LOW_CONFIDENCE`, `ADMIN_TOKEN`, `CORS_ORIGINS`. Voir `configs/environments/*.env`.

## Contrat modèle ↔ API

Chaque tâche est servie depuis `MODEL_DIR/<task>/` :
- `model.onnx` : entrée `input` (batch × 3 × 224 × 224, float32 normalisé), sortie `logits` ;
- `model_meta.json` : classes, taille d'image, mean/std, TTA, métriques, lineage ;
- `manifest.json` (facultatif) : version et alias du Registry.

Ces fichiers sont produits par le stage DVC `evaluate`, puis exportés par `python -m src.models.registry export`.

## Tests

`tests/integration/test_api.py` couvre les endpoints, la validation des payloads, un budget de latence (p95 < 500 ms), les métriques Prometheus, le feedback, le webhook et la documentation OpenAPI.
