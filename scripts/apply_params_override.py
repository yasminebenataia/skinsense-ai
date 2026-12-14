"""Fusionne un fichier de surcharges dans params.yaml (profil CI / démo).

  python scripts/apply_params_override.py configs/params.ci.yaml [--params params.yaml]

À n'utiliser que dans un environnement jetable (runner CI) : params.yaml est réécrit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("override")
    ap.add_argument("--params", default="params.yaml")
    a = ap.parse_args()
    base = yaml.safe_load(Path(a.params).read_text(encoding="utf-8"))
    over = yaml.safe_load(Path(a.override).read_text(encoding="utf-8")) or {}
    Path(a.params).write_text(yaml.safe_dump(deep_merge(base, over), sort_keys=False, allow_unicode=True),
                              encoding="utf-8")
    print(f"{a.params} <- {a.override}")


if __name__ == "__main__":
    main()
