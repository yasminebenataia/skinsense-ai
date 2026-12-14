"""MLflow Model Registry : enregistrement, promotion (model gate), rollback et export de service.

Convention (cours, MLflow >= 2.9 : alias plutôt que stages) :
  - alias `challenger` = candidat validé techniquement -> servi en STAGING ;
  - alias `champion`   = modèle retenu                -> servi en PRODUCTION ;
  - on ne supprime JAMAIS une version : le rollback repointe `champion` vers une version antérieure.

  python -m src.models.registry register --task skin_type          # run du meilleur modèle -> vN @challenger
  python -m src.models.registry promote  --task skin_type          # gate : challenger >= champion + min_gain ?
  python -m src.models.registry rollback --task skin_type [--version 3] --reason "drift"
  python -m src.models.registry export   --task skin_type --alias champion --out models/serving
  python -m src.models.registry status   --task skin_type
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.utils.config import aliases, load_params, registry_name, tracking_uri

GATE_METRIC = "eval_test_f1_macro"          # F1 macro du stage evaluate (test figé)
FALLBACK_METRIC = "test_f1_macro"


def _client(params: dict, uri: str | None = None) -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri(params, uri))
    return MlflowClient()


def _metric(client: MlflowClient, run_id: str, name: str = GATE_METRIC) -> float | None:
    metrics = client.get_run(run_id).data.metrics
    value = metrics.get(name, metrics.get(FALLBACK_METRIC))
    return None if value is None else float(value)


def _registered(client: MlflowClient, name: str) -> bool:
    try:
        client.get_registered_model(name)
        return True
    except MlflowException:
        return False


def _version_by_alias(client: MlflowClient, name: str, alias: str):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def quality_gate(score: float | None, latency_ms: float | None, parity_ok: bool | None,
                 champion_score: float | None, min_f1: float, max_latency_ms: float | None,
                 min_gain: float) -> tuple[bool, list[str]]:
    """Fonction pure (testée unitairement) : renvoie (accepté, raisons du refus)."""
    reasons = []
    if score is None:
        reasons.append("métrique d'évaluation absente")
    elif score < min_f1:
        reasons.append(f"F1 {score:.4f} < seuil {min_f1:.4f}")
    if max_latency_ms is not None and latency_ms is not None and latency_ms > max_latency_ms:
        reasons.append(f"latence {latency_ms:.1f} ms > {max_latency_ms:.1f} ms")
    if parity_ok is False:
        reasons.append("parité PyTorch/ONNX non respectée")
    if score is not None and champion_score is not None and score < champion_score + min_gain:
        reasons.append(f"non-régression : {score:.4f} < champion {champion_score:.4f} + {min_gain}")
    return not reasons, reasons


def _thresholds(params: dict) -> tuple[float, float | None, float]:
    q = params.get("quality", {})
    min_f1 = float(os.getenv("MIN_MODEL_F1", q.get("min_f1", 0.0)))
    lat = os.getenv("MAX_MODEL_LATENCY_MS", q.get("max_latency_ms"))
    min_gain = float(os.getenv("MIN_MODEL_GAIN", params.get("registry", {}).get("min_gain", 0.0)))
    return min_f1, (float(lat) if lat not in (None, "") else None), min_gain


def register(task: str, params: dict, run_id: str | None = None, uri: str | None = None) -> dict:
    """Enregistre le modèle du run (par défaut : models/<task>/train_summary.json) et pose @challenger."""
    client = _client(params, uri)
    name = registry_name(task, params)
    staging_alias, _ = aliases(params)
    if run_id is None:
        summary = Path(f"models/{task}/train_summary.json")
        if not summary.is_file():
            raise SystemExit(f"{summary} absent : lance d'abord `dvc repro train@{task}`.")
        run_id = json.loads(summary.read_text(encoding="utf-8"))["run_id"]
    run = client.get_run(run_id)
    m = run.data.metrics
    score, latency = _metric(client, run_id), m.get("eval_latency_ms_onnx_cpu", m.get("latency_ms_cpu"))
    parity = m.get("eval_onnx_parity_ok")
    min_f1, max_lat, _ = _thresholds(params)
    ok, reasons = quality_gate(score, latency, None if parity is None else bool(parity), None,
                               min_f1, max_lat, 0.0)
    if not ok:
        raise SystemExit(f"Validation technique refusée ({task}) : {'; '.join(reasons)}")

    existing = [v for v in client.search_model_versions(f"name='{name}'") if v.run_id == run_id] \
        if _registered(client, name) else []
    if existing:  # idempotent : `dvc repro` sans changement ne crée pas de nouvelle version
        mv = max(existing, key=lambda v: int(v.version))
    else:
        mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    client.set_registered_model_alias(name, staging_alias, mv.version)
    tags = {"arch": run.data.tags.get("arch", "?"), "gate_metric": GATE_METRIC,
            "gate_score": f"{score:.4f}", "git_commit": run.data.tags.get("git_commit", "?"),
            "dvc_data_version": run.data.tags.get("dvc_data_version", "?"),
            "registered_at": datetime.now(UTC).isoformat(timespec="seconds")}
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, v)
    out = {"task": task, "name": name, "version": int(mv.version), "alias": staging_alias,
           "run_id": run_id, "score": score, **tags}
    print(json.dumps(out, indent=2))
    return out


def promote(task: str, params: dict, uri: str | None = None, force: bool = False) -> dict:
    """Model gate : @challenger devient @champion s'il passe les seuils et ne régresse pas."""
    client = _client(params, uri)
    name = registry_name(task, params)
    staging_alias, prod_alias = aliases(params)
    cand = _version_by_alias(client, name, staging_alias)
    if cand is None:
        raise SystemExit(f"Aucune version @{staging_alias} pour {name}.")
    champ = _version_by_alias(client, name, prod_alias)
    if champ is not None and champ.version == cand.version:
        return {"task": task, "promoted": False, "reason": "déjà champion", "version": int(cand.version)}
    cm = client.get_run(cand.run_id).data.metrics
    score = _metric(client, cand.run_id)
    champ_score = _metric(client, champ.run_id) if champ is not None else None
    min_f1, max_lat, min_gain = _thresholds(params)
    parity = cm.get("eval_onnx_parity_ok")
    ok, reasons = quality_gate(score, cm.get("eval_latency_ms_onnx_cpu", cm.get("latency_ms_cpu")),
                               None if parity is None else bool(parity), champ_score, min_f1, max_lat, min_gain)
    decision = {"task": task, "candidate_version": int(cand.version), "candidate_score": score,
                "champion_version": int(champ.version) if champ else None, "champion_score": champ_score,
                "promoted": ok or force, "reasons": reasons, "forced": force and not ok}
    if ok or force:
        client.set_registered_model_alias(name, prod_alias, cand.version)
        client.set_model_version_tag(name, cand.version, "promoted_by", os.getenv("PROMOTED_BY", "pipeline"))
        client.set_model_version_tag(name, cand.version, "promoted_at",
                                     datetime.now(UTC).isoformat(timespec="seconds"))
        if champ is not None:
            client.set_model_version_tag(name, cand.version, "previous_champion", champ.version)
            client.set_model_version_tag(name, champ.version, "archived_reason",
                                         f"remplacé par v{cand.version}")
    print(json.dumps(decision, indent=2, ensure_ascii=False))
    return decision


def rollback(task: str, params: dict, version: int | None = None, reason: str = "rollback manuel",
             uri: str | None = None) -> dict:
    """Repointe @champion vers `version` (ou la version précédente enregistrée dans les tags)."""
    client = _client(params, uri)
    name = registry_name(task, params)
    _, prod_alias = aliases(params)
    current = _version_by_alias(client, name, prod_alias)
    if version is None:
        if current is None:
            raise SystemExit(f"Aucun @{prod_alias} actuel pour {name} : précise --version.")
        prev = current.tags.get("previous_champion")
        version = int(prev) if prev else int(current.version) - 1
    if version < 1:
        raise SystemExit("Aucune version antérieure disponible pour le rollback.")
    client.get_model_version(name, str(version))  # lève une erreur si la version n'existe pas
    client.set_registered_model_alias(name, prod_alias, version)
    client.set_model_version_tag(name, version, "rollback_reason", reason)
    client.set_model_version_tag(name, version, "rollback_at",
                                 datetime.now(UTC).isoformat(timespec="seconds"))
    out = {"task": task, "name": name, "alias": prod_alias, "from_version":
           int(current.version) if current else None, "to_version": int(version), "reason": reason}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def export_serving(task: str, params: dict, alias: str, out_dir: str | Path = "models/serving",
                   uri: str | None = None) -> dict:
    """Télécharge model.onnx + model_meta.json de la version @alias vers <out>/<task>/ (+ manifeste)."""
    client = _client(params, uri)
    name = registry_name(task, params)
    mv = _version_by_alias(client, name, alias)
    if mv is None:
        raise SystemExit(f"Aucune version @{alias} pour {name}.")
    dest = Path(out_dir) / task
    dest.mkdir(parents=True, exist_ok=True)
    local = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="serving"))
    for f in ("model.onnx", "model_meta.json"):
        if not (local / f).is_file():
            raise FileNotFoundError(f"{f} absent du run {mv.run_id} : relance le stage evaluate.")
        shutil.copy2(local / f, dest / f)
    meta = json.loads((dest / "model_meta.json").read_text(encoding="utf-8"))
    meta.update(model_version=str(mv.version), registry_name=name, alias=alias)
    (dest / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    manifest = {"task": task, "registry_name": name, "version": int(mv.version), "alias": alias,
                "run_id": mv.run_id, "source": "mlflow",
                "exported_at": datetime.now(UTC).isoformat(timespec="seconds")}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


def export_local(task: str, out_dir: str | Path = "models/serving", src_dir: str | Path = "models") -> dict:
    """Sans Registry (CI, poste isolé) : copie les sorties DVC du stage evaluate."""
    src, dest = Path(src_dir) / task, Path(out_dir) / task
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("model.onnx", "model_meta.json"):
        if not (src / f).is_file():
            raise FileNotFoundError(f"{src / f} absent : lance `dvc repro evaluate@{task}`.")
        shutil.copy2(src / f, dest / f)
    manifest = {"task": task, "version": "local", "alias": "local", "source": "dvc",
                "exported_at": datetime.now(UTC).isoformat(timespec="seconds")}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def status(task: str, params: dict, uri: str | None = None) -> dict:
    client = _client(params, uri)
    name = registry_name(task, params)
    try:
        rm = client.get_registered_model(name)
    except MlflowException:
        return {"name": name, "exists": False}
    versions = client.search_model_versions(f"name='{name}'")
    out = {"name": name, "aliases": {k: int(v) for k, v in rm.aliases.items()},
           "versions": sorted([{"version": int(v.version), "run_id": v.run_id,
                                "score": v.tags.get("gate_score"), "arch": v.tags.get("arch")}
                               for v in versions], key=lambda d: d["version"])}
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["register", "promote", "rollback", "export", "export-local", "status"])
    ap.add_argument("--task", choices=["skin_type", "skin_problem"], required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--reason", default="rollback manuel")
    ap.add_argument("--alias", default=None, help="export : alias à servir (défaut : champion)")
    ap.add_argument("--out", default="models/serving")
    ap.add_argument("--force", action="store_true", help="promote : ignorer le gate (tracé dans les tags)")
    a = ap.parse_args()
    params = load_params(a.params)
    if a.action == "register":
        register(a.task, params, a.run_id, a.tracking_uri)
    elif a.action == "promote":
        decision = promote(a.task, params, a.tracking_uri, a.force)
        if not decision["promoted"] and decision.get("reason") != "déjà champion":
            raise SystemExit(2)  # code non nul : la CI/CT sait que le gate a refusé
    elif a.action == "rollback":
        rollback(a.task, params, a.version, a.reason, a.tracking_uri)
    elif a.action == "export":
        export_serving(a.task, params, a.alias or aliases(params)[1], a.out, a.tracking_uri)
    elif a.action == "export-local":
        print(json.dumps(export_local(a.task, a.out), indent=2))
    else:
        status(a.task, params, a.tracking_uri)


if __name__ == "__main__":
    main()
