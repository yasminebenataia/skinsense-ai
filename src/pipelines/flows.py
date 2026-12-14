"""Orchestration Prefect 3 des workflows ML de SkinSense AI.

Flows (chacun planifiable et visible dans l'UI Prefect, http://localhost:4200) :
  - ingestion_flow        : intègre les nouvelles images de data/incoming/, les valide, versionne (DVC) ;
  - training_flow         : data gate -> `dvc repro` -> Registry (@challenger) -> model gate (@champion)
                            -> export du modèle servi -> rechargement à chaud de l'API ;
  - drift_monitoring_flow : drift Evidently sur les prédictions loguées -> Pushgateway -> CT si drift ;
  - continuous_training_flow : ingestion puis réentraînement si assez de nouvelles données.

Exécution directe :  python -m src.pipelines.flows training --tasks skin_type
Planification     :  python -m src.pipelines.serve   (voir aussi prefect.yaml pour work pool + worker)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import timedelta
from pathlib import Path

import httpx
from prefect import flow, get_run_logger, task
from prefect.cache_policies import INPUTS
from prefect.tasks import exponential_backoff

from src.utils.config import ROOT, aliases, load_params

TASKS = ["skin_type", "skin_problem"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------------------------------------------------------------------------ hooks
def notify_failure(flow, flow_run, state):
    """Hook on_failure : log + webhook (Slack/Teams/Alertmanager compatible) si ALERT_WEBHOOK_URL."""
    message = f"[SkinSense] flow '{flow.name}' run '{flow_run.name}' : {state.name} — {state.message}"
    print(message)
    url = os.getenv("ALERT_WEBHOOK_URL")
    if url:
        try:
            httpx.post(url, json={"text": message}, timeout=10)
        except httpx.HTTPError as exc:
            print(f"Webhook d'alerte injoignable : {exc}")


def _run(cmd: list[str], logger, check: bool = True) -> subprocess.CompletedProcess:
    logger.info("$ %s", " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.stdout:
        logger.info(res.stdout[-4000:])
    if res.returncode != 0:
        logger.error(res.stderr[-4000:])
        if check:
            raise RuntimeError(f"Commande en échec ({res.returncode}) : {' '.join(cmd)}")
    return res


# ------------------------------------------------------------------------------------ tasks
@task(name="ingest-new-images", retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=5),
      retry_jitter_factor=0.5)
def ingest_new_images(task_name: str, incoming_root: str, params: dict) -> int:
    """Déplace data/incoming/<task>/<classe>/*.jpg vers le dossier de classe du dataset (idempotent)."""
    from src.data.dataset import FOLDER_ALIASES, _norm, resolve_class_dirs

    logger = get_run_logger()
    incoming = Path(ROOT, incoming_root, task_name)
    if not incoming.is_dir():
        logger.info("Aucun dossier entrant pour %s", task_name)
        return 0
    _, class_dirs = resolve_class_dirs(task_name, str(Path(ROOT, params["data"]["dirs"][task_name])))
    moved = 0
    for folder in incoming.iterdir():
        label = FOLDER_ALIASES.get(_norm(folder.name))
        if not folder.is_dir() or label not in class_dirs:
            continue
        for img in folder.iterdir():
            if img.suffix.lower() in IMG_EXT:
                target = class_dirs[label] / img.name
                if not target.exists():           # rejouable sans doublon
                    shutil.move(str(img), target)
                    moved += 1
                else:
                    img.unlink()
    logger.info("%s : %d nouvelles images intégrées", task_name, moved)
    return moved


@task(name="validate-data", cache_policy=INPUTS, cache_expiration=timedelta(minutes=10))
def validate_data(task_name: str, data_dir: str) -> dict:
    """DATA GATE : lève une exception (et arrête le flow) si le dataset est invalide."""
    from src.data.validate import validate_dataset

    return validate_dataset(task_name, str(Path(ROOT, data_dir)))


@task(name="dvc-version-data", retries=2, retry_delay_seconds=10)
def dvc_version_data(data_dirs: list[str]) -> None:
    """`dvc add` des dossiers suivis par un fichier .dvc, puis `dvc push` (non bloquant si pas de remote)."""
    logger = get_run_logger()
    for d in data_dirs:
        top = Path(d).parts[0] + "/" + Path(d).parts[1] if len(Path(d).parts) > 1 else d
        for candidate in (d, top):
            if Path(ROOT, f"{candidate}.dvc").is_file():
                _run(["dvc", "add", candidate], logger)
                break
    _run(["dvc", "push"], logger, check=False)


@task(name="dvc-repro", timeout_seconds=6 * 3600)  # erreur déterministe : pas de retry
def dvc_repro(targets: list[str], force: bool = False) -> str:
    logger = get_run_logger()
    _run(["dvc", "repro", *(["--force"] if force else []), *targets], logger)
    status = _run(["dvc", "metrics", "show", "--json"], logger, check=False)
    return status.stdout


@task(name="register-challenger")
def register_challenger(task_name: str, params: dict) -> dict:
    from src.models.registry import register

    return register(task_name, params)


@task(name="model-gate-promote")
def model_gate(task_name: str, params: dict) -> dict:
    """MODEL GATE : @challenger -> @champion seulement s'il passe les seuils et ne régresse pas."""
    from src.models.registry import promote

    return promote(task_name, params)


@task(name="export-serving-model", retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=5))
def export_serving(task_name: str, params: dict, alias: str, out_dir: str) -> dict:
    from src.models.registry import export_serving as _export

    return _export(task_name, params, alias, Path(ROOT, out_dir))


@task(name="reload-api", retries=3, retry_delay_seconds=exponential_backoff(backoff_factor=2),
      retry_jitter_factor=0.5)
def reload_api(api_url: str) -> dict:
    r = httpx.post(f"{api_url.rstrip('/')}/admin/reload",
                   headers={"X-Admin-Token": os.getenv("ADMIN_TOKEN", "")}, timeout=30)
    r.raise_for_status()
    return r.json()


@task(name="drift-check")
def drift_check(task_name: str, params: dict, log_path: str, window: int) -> dict:
    from src.monitoring.drift import detect_drift, push_metrics

    summary = detect_drift(task_name, params, log_path=str(Path(ROOT, log_path)), window=window,
                           out_dir=Path(ROOT, "reports/monitoring"), root=ROOT)
    push_metrics(summary)
    return {k: v for k, v in summary.items() if k != "columns"}


@task(name="trigger-ct-github", retries=2, retry_delay_seconds=10)
def trigger_github_ct(reason: str) -> bool:
    """Déclenche le workflow GitHub Actions `ct.yml` (repository_dispatch) si GITHUB_TOKEN est fourni."""
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not (token and repo):
        return False
    r = httpx.post(f"https://api.github.com/repos/{repo}/dispatches", timeout=20,
                   headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                   json={"event_type": "retrain", "client_payload": {"reason": reason}})
    r.raise_for_status()
    return True


# ------------------------------------------------------------------------------------ flows
@flow(name="ingestion", log_prints=True, on_failure=[notify_failure])
def ingestion_flow(tasks: list[str] = TASKS, incoming_root: str = "data/incoming",
                   version_with_dvc: bool = True) -> dict:
    params = load_params()
    moved = {t: ingest_new_images(t, incoming_root, params) for t in tasks}
    for t in tasks:
        if moved[t]:
            validate_data(t, params["data"]["dirs"][t])
    if version_with_dvc and any(moved.values()):
        dvc_version_data([params["data"]["dirs"][t] for t in tasks if moved[t]])
    return moved


@flow(name="training-pipeline", log_prints=True, on_failure=[notify_failure],
      retries=0, timeout_seconds=12 * 3600)
def training_flow(tasks: list[str] = TASKS, promote: bool = True, deploy: bool = True,
                  api_url: str | None = None, serving_dir: str = "models/serving",
                  force_repro: bool = False) -> dict:
    """ingestion déjà faite -> validation -> dvc repro -> registry -> gate -> déploiement du champion."""
    params = load_params()
    staging_alias, prod_alias = aliases(params)
    api_url = api_url or os.getenv("API_URL")
    for t in tasks:                                       # data gate (arrête le flow si invalide)
        validate_data(t, params["data"]["dirs"][t])
    targets = [f"{stage}@{t}" for t in tasks for stage in ("evaluate", "crossval")]
    dvc_repro(targets, force_repro)
    results = {}
    for t in tasks:
        reg = register_challenger(t, params)
        decision = model_gate(t, params) if promote else {"promoted": False, "reasons": ["promotion désactivée"]}
        results[t] = {"registered_version": reg["version"], **decision}
        if deploy:
            alias = prod_alias if decision.get("promoted") else staging_alias
            if decision.get("promoted") or os.getenv("APP_ENV") == "staging":
                export_serving(t, params, alias, serving_dir)
    if deploy and api_url:
        try:
            results["api_reload"] = reload_api(api_url)
        except Exception as exc:  # noqa: BLE001  (API arrêtée : le modèle sera pris au prochain démarrage)
            results["api_reload"] = f"échec : {exc}"
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    return results


@flow(name="drift-monitoring", log_prints=True, on_failure=[notify_failure])
def drift_monitoring_flow(tasks: list[str] = TASKS, log_path: str = "logs/predictions.jsonl",
                          window: int = 500, retrain_on_drift: bool = True) -> dict:
    params = load_params()
    summaries = {t: drift_check(t, params, log_path, window) for t in tasks}
    drifted = [t for t, s in summaries.items() if s.get("drift_detected")]
    if drifted and retrain_on_drift:
        reason = f"drift détecté sur {drifted}"
        print(f"⚠ {reason} -> déclenchement du réentraînement (CT)")
        if not trigger_github_ct(reason):
            training_flow(tasks=drifted)
    summaries["drifted_tasks"] = drifted
    return summaries


@flow(name="continuous-training", log_prints=True, on_failure=[notify_failure])
def continuous_training_flow(tasks: list[str] = TASKS, min_new_images: int = 20,
                             incoming_root: str = "data/incoming") -> dict:
    moved = ingestion_flow(tasks, incoming_root)
    to_retrain = [t for t, n in moved.items() if n >= min_new_images]
    if not to_retrain:
        print(f"Pas assez de nouvelles données ({moved}, seuil {min_new_images}) : pas de réentraînement.")
        return {"ingested": moved, "retrained": []}
    return {"ingested": moved, "retrained": to_retrain, "training": training_flow(tasks=to_retrain)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flow", choices=["ingestion", "training", "drift", "ct"])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--api-url", default=None)
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--no-retrain", action="store_true")
    ap.add_argument("--min-new-images", type=int, default=20)
    ap.add_argument("--window", type=int, default=500, help="drift : nb de prédictions récentes analysées")
    a = ap.parse_args()
    if a.flow == "ingestion":
        ingestion_flow(a.tasks)
    elif a.flow == "training":
        training_flow(a.tasks, promote=not a.no_promote, api_url=a.api_url)
    elif a.flow == "drift":
        drift_monitoring_flow(a.tasks, window=a.window, retrain_on_drift=not a.no_retrain)
    else:
        continuous_training_flow(a.tasks, a.min_new_images)


if __name__ == "__main__":
    main()
