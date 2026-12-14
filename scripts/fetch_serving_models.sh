#!/usr/bin/env bash
# Prépare models/serving/<task>/ avant le build de l'image API (CD), par ordre de préférence :
#   1. MLflow Model Registry (alias MODEL_ALIAS, si MLFLOW_TRACKING_URI est joignable) ;
#   2. sorties DVC du stage evaluate (dvc pull models/<task>/model.onnx) ;
#   3. modèle de démonstration entraîné sur données synthétiques (CI sans secrets) — signalé.
set -euo pipefail
ALIAS="${MODEL_ALIAS:-champion}"
for TASK in skin_type skin_problem; do
  if [ -n "${MLFLOW_TRACKING_URI:-}" ] && python -m src.models.registry export --task "$TASK" --alias "$ALIAS" --out models/serving; then
    echo "[models] ${TASK} : Registry @${ALIAS}"; continue
  fi
  if dvc pull "models/${TASK}/model.onnx" "models/${TASK}/model_meta.json" 2>/dev/null \
     && python -m src.models.registry export-local --task "$TASK" --out models/serving; then
    echo "[models] ${TASK} : sorties DVC"; continue
  fi
  echo "[models] ${TASK} : AUCUNE source -> modèle de DÉMONSTRATION (données synthétiques)"
  NEED_DEMO=1
done
if [ "${NEED_DEMO:-0}" = "1" ]; then
  bash scripts/build_demo_model.sh
fi
ls -R models/serving
