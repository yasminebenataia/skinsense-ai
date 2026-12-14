#!/usr/bin/env bash
# Pipeline complet sur données SYNTHÉTIQUES (CI, démo hors-ligne) : génère les images, applique le
# profil CI de params.yaml, lance `dvc repro` puis exporte les modèles servis dans models/serving.
# /!\ réécrit params.yaml : à utiliser dans un clone jetable (runner CI) ou après `git stash`.
set -euo pipefail
python -m src.data.synthetic --out /tmp/skinsense-synth --per-class "${PER_CLASS:-30}"
mkdir -p data/processed "data/raw/Facial Skin"
cp -r /tmp/skinsense-synth/skin_type data/processed/
cp -r /tmp/skinsense-synth/skin_problem "data/raw/Facial Skin/"
python scripts/apply_params_override.py configs/params.ci.yaml
dvc repro
for TASK in skin_type skin_problem; do
  python -m src.models.registry export-local --task "$TASK" --out models/serving
done
