#!/usr/bin/env bash
# Rollback d'un environnement.
#   scripts/rollback.sh image <staging|prod> [tag]   # redéploie l'image précédente (ou le tag donné)
#   scripts/rollback.sh model <task> [version]       # repointe @champion vers la version précédente
#                                                    # du Model Registry, ré-exporte et recharge l'API
set -euo pipefail
KIND="${1:?usage: rollback.sh <image|model> ...}"
case "$KIND" in
  image)
    ENV="${2:?environnement manquant}"
    TAG="${3:-$(cat ".deploy/${ENV}.previous" 2>/dev/null || true)}"
    [ -z "$TAG" ] && { echo "Aucune version précédente connue pour ${ENV}"; exit 1; }
    echo "[rollback] ${ENV} -> image ${TAG}"
    scripts/deploy.sh "$ENV" "$TAG"
    ;;
  model)
    TASK="${2:?tâche manquante (skin_type|skin_problem)}"
    VERSION_ARG=()
    [ -n "${3:-}" ] && VERSION_ARG=(--version "$3")
    python -m src.models.registry rollback --task "$TASK" "${VERSION_ARG[@]}" --reason "${REASON:-rollback manuel}"
    python -m src.models.registry export --task "$TASK" --alias champion --out models/serving
    curl -sf -X POST "${API_URL:-http://localhost:8000}/admin/reload" -H "X-Admin-Token: ${ADMIN_TOKEN:-}" \
      && echo "[rollback] API rechargée" || echo "[rollback] API non rechargée (redémarrer le service)"
    ;;
  *) echo "type inconnu : $KIND"; exit 2 ;;
esac
