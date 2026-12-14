"""Traçabilité : commit Git + version DVC des données (tags MLflow et métadonnées du modèle)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from src.utils.config import ROOT


def _git(*args: str) -> str:
    try:
        res = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, cwd=ROOT)
        return res.stdout.strip() if res.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def git_commit(short: bool = False) -> str:
    return _git("rev-parse", "--short", "HEAD") if short else _git("rev-parse", "HEAD")


def git_dirty() -> bool:
    return bool(_git("status", "--porcelain"))


def git_branch() -> str:
    return _git("rev-parse", "--abbrev-ref", "HEAD")


def dvc_data_version(data_dir: str | Path) -> str:
    """Empreinte DVC (md5 .dir) du dossier de données.

    1) fichier <dossier>.dvc ou <parent>.dvc (dvc add) ; 2) dvc.lock (dépendance d'un stage).
    """
    data_dir = Path(data_dir)
    for candidate in (data_dir, *data_dir.parents):
        dvc_file = ROOT / f"{candidate}.dvc"
        if str(candidate) not in ("", ".") and dvc_file.is_file():
            try:
                meta = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
                return str(meta["outs"][0]["md5"])
            except Exception:  # noqa: BLE001
                break
    lock = ROOT / "dvc.lock"
    if lock.is_file():
        try:
            stages = yaml.safe_load(lock.read_text(encoding="utf-8")).get("stages", {})
            for stage in stages.values():
                for dep in stage.get("deps", []):
                    if Path(dep["path"]) == data_dir:
                        return str(dep.get("md5", "inconnue"))
        except Exception:  # noqa: BLE001
            pass
    return "inconnue"


def lineage_tags(data_dir: str | Path | None = None) -> dict[str, str]:
    tags = {"git_commit": git_commit() or "inconnu", "git_branch": git_branch() or "inconnue",
            "git_dirty": str(git_dirty())}
    if data_dir is not None:
        tags["dvc_data_version"] = dvc_data_version(data_dir)
    return tags
