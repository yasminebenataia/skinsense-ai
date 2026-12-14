"""Exporte la spécification OpenAPI de l'API (docs/openapi.json) sans démarrer de serveur."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api.main import app  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/openapi.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(app.openapi(), indent=2, ensure_ascii=False), encoding="utf-8")
print(f"OpenAPI -> {out}")
