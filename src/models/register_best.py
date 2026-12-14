"""Compatibilité : ancienne commande d'enregistrement (voir src/models/registry.py).

  python -m src.models.register_best --task skin_type              # == registry register
  python -m src.models.register_best --task skin_type --promote    # == registry promote (model gate)
  python -m src.models.register_best --task skin_type --export-backend
"""
from __future__ import annotations

import argparse

from src.models import registry
from src.utils.config import aliases, load_params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["skin_type", "skin_problem"])
    ap.add_argument("--params", default=None)
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--export-backend", action="store_true")
    ap.add_argument("--backend-dir", default="models/serving")
    args = ap.parse_args()
    params = load_params(args.params)
    if args.promote:
        registry.promote(args.task, params, args.tracking_uri)
        return
    registry.register(args.task, params, uri=args.tracking_uri)
    if args.export_backend:
        registry.export_serving(args.task, params, aliases(params)[0], args.backend_dir, args.tracking_uri)


if __name__ == "__main__":
    main()
