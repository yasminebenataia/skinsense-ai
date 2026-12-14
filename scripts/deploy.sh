#!/usr/bin/env bash
# Déploiement d'une image API taguée dans un environnement, avec smoke test et ROLLBACK automatique.
#   scripts/deploy.sh <staging|prod> <image_tag>
# Variables : REGISTRY (défaut localhost:5001), DEPLOY_SSH_HOST (déploiement distant via SSH, facultatif)
set -euo pipefail
ENV="${1:?usage: deploy.sh <staging|prod> <image_tag>}"
TAG="${2:?image tag manquant}"
REGISTRY="${REGISTRY:-localhost:5001}"
PROJECT="skinsense-${ENV}"
PORT=$([ "$ENV" = "prod" ] && echo 8000 || echo 8001)
STATE_DIR=".deploy"
mkdir -p "$STATE_DIR"
PREVIOUS="$(cat "${STATE_DIR}/${ENV}.current" 2>/dev/null || true)"

compose() {
  IMAGE_TAG="$1" REGISTRY="$REGISTRY" docker compose -p "$PROJECT" \
    -f docker-compose.yml -f "docker-compose.${ENV}.yml" up -d --no-deps --pull missing api
}

remote() {  # exécution sur un hôte distant si DEPLOY_SSH_HOST est défini
  if [ -n "${DEPLOY_SSH_HOST:-}" ]; then
    ssh -o StrictHostKeyChecking=accept-new "$DEPLOY_SSH_HOST" \
      "cd ${DEPLOY_PATH:-~/skinsense-ai} && REGISTRY=$REGISTRY ADMIN_TOKEN=${ADMIN_TOKEN:-} scripts/deploy.sh $ENV $TAG"
    exit $?
  fi
}
remote

echo "[deploy] ${ENV} : ${REGISTRY}/skinsense-api:${TAG} (précédent : ${PREVIOUS:-aucun})"
compose "$TAG"
if scripts/smoke_test.sh "http://localhost:${PORT}" 90; then
  [ -n "$PREVIOUS" ] && [ "$PREVIOUS" != "$TAG" ] && echo "$PREVIOUS" > "${STATE_DIR}/${ENV}.previous"
  echo "$TAG" > "${STATE_DIR}/${ENV}.current"
  echo "[deploy] ${ENV} OK -> ${TAG}"
else
  echo "[deploy] smoke test KO -> ROLLBACK"
  if [ -n "$PREVIOUS" ]; then
    compose "$PREVIOUS"
    scripts/smoke_test.sh "http://localhost:${PORT}" 90 && echo "[deploy] rollback vers ${PREVIOUS} OK"
  else
    echo "[deploy] aucune version précédente : arrêt du service défaillant"
    docker compose -p "$PROJECT" -f docker-compose.yml -f "docker-compose.${ENV}.yml" stop api
  fi
  exit 1
fi
