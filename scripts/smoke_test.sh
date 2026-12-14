#!/usr/bin/env bash
# Tests de fumée post-déploiement : /ready, /predict sur une image, /metrics.
#   scripts/smoke_test.sh http://localhost:8000 [timeout_s]
set -euo pipefail
URL="${1:-http://localhost:8000}"
TIMEOUT="${2:-90}"
PY="${PYTHON:-python3}"

echo "[smoke] attente de ${URL}/ready (max ${TIMEOUT}s)"
for _ in $(seq 1 "$TIMEOUT"); do
  if curl -sf "${URL}/ready" > /dev/null; then break; fi
  sleep 1
done
curl -sf "${URL}/ready" || { echo "[smoke] ÉCHEC : /ready ne répond pas"; exit 1; }
echo

IMG="$(mktemp --suffix=.jpg)"
"$PY" - "$IMG" <<'PY'
import sys
import numpy as np
from PIL import Image
rng = np.random.default_rng(0)
arr = (np.ones((160, 160, 3)) * [200, 160, 135] + rng.normal(0, 8, (160, 160, 3))).clip(0, 255).astype("uint8")
Image.fromarray(arr).save(sys.argv[1], quality=92)
PY
RESP="$(curl -sf -X POST "${URL}/predict" -F "file=@${IMG};type=image/jpeg")" || { echo "[smoke] ÉCHEC : /predict"; exit 1; }
rm -f "$IMG"
echo "$RESP" | "$PY" -c "import sys,json; r=json.load(sys.stdin); assert r['predictions'], r; print('[smoke] /predict OK', {t:p['label'] for t,p in r['predictions'].items()}, r['latency_ms'],'ms')"
curl -sf "${URL}/metrics" | grep -q skinsense_predictions_total || { echo "[smoke] ÉCHEC : /metrics"; exit 1; }
echo "[smoke] OK"
