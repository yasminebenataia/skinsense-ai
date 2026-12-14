#!/bin/bash
# Point d'entrée de l'image d'entraînement : prépare DVC puis exécute la commande (CMD).
set -euo pipefail

git config --global --add safe.directory /app 2>/dev/null || true
if [ ! -d .git ]; then
  # Hors dépôt Git (image autonome) : DVC fonctionne sans SCM.
  dvc config --local core.no_scm true
fi

# Remote DVC fourni par l'environnement (jamais dans l'image)
if [ -n "${DVC_REMOTE_URL:-}" ]; then
  dvc remote add --local --force -d ci "${DVC_REMOTE_URL}"
  [ -n "${DVC_REMOTE_ENDPOINT:-}" ] && dvc remote modify --local ci endpointurl "${DVC_REMOTE_ENDPOINT}"
  [ -n "${AWS_ACCESS_KEY_ID:-}" ] && dvc remote modify --local ci access_key_id "${AWS_ACCESS_KEY_ID}"
  [ -n "${AWS_SECRET_ACCESS_KEY:-}" ] && dvc remote modify --local ci secret_access_key "${AWS_SECRET_ACCESS_KEY}"
fi

if [ "${DVC_PULL:-false}" = "true" ]; then
  echo "[entrypoint] dvc pull..."
  dvc pull   # set -e : on n'entraîne JAMAIS sans les données
fi

exec "$@"   # SIGTERM/SIGINT transmis directement au processus Python
