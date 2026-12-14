#!/usr/bin/env bash
# Configure le remote DVC partagé de l'équipe. Les identifiants vont dans .dvc/config.local (non commité).
#   scripts/setup_dvc_remote.sh local                          # dossier ../skinsense-dvc-storage (défaut)
#   scripts/setup_dvc_remote.sh minio                          # MinIO du docker compose (profil storage)
#   scripts/setup_dvc_remote.sh s3 s3://mon-bucket/skinsense   # AWS S3
#   scripts/setup_dvc_remote.sh gdrive gdrive://<folder_id>    # Google Drive (pip install "dvc[gdrive]")
set -euo pipefail
KIND="${1:-local}"
case "$KIND" in
  local)  dvc remote default local ;;
  minio)
    dvc remote modify --local minio access_key_id "${AWS_ACCESS_KEY_ID:-minioadmin}"
    dvc remote modify --local minio secret_access_key "${AWS_SECRET_ACCESS_KEY:-minioadmin}"
    python - <<'PY'
import boto3, os
s3 = boto3.client("s3", endpoint_url="http://localhost:9000",
                  aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
                  aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"))
if "skinsense-dvc" not in [b["Name"] for b in s3.list_buckets()["Buckets"]]:
    s3.create_bucket(Bucket="skinsense-dvc")
print("bucket skinsense-dvc prêt")
PY
    dvc remote default minio ;;
  s3)     dvc remote add -f -d s3 "${2:?URL s3://...}" ;;
  gdrive) dvc remote add -f -d gdrive "${2:?URL gdrive://...}" ;;
  *) echo "remote inconnu : $KIND"; exit 2 ;;
esac
dvc remote list
