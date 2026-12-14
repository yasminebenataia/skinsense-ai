"""Compatibilité : exporte la version @champion (production) vers le dossier servi par l'API.

  python -m src.models.deploy_production --task skin_type [--alias challenger] [--output-dir models/serving]
"""
from __future__ import annotations

import argparse

from src.models.registry import export_serving
from src.utils.config import aliases, load_params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["skin_type", "skin_problem"], required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--output-dir", default="models/serving")
    ap.add_argument("--alias", default=None)
    ap.add_argument("--tracking-uri")
    args = ap.parse_args()
    params = load_params(args.params)
    export_serving(args.task, params, args.alias or aliases(params)[1], args.output_dir, args.tracking_uri)


if __name__ == "__main__":
    main()
