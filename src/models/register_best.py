
"""Enregistre le meilleur run dans le Model Registry MLflow.

skin_type:
    Sélection sur val_f1_best.

skin_problem:
    Utilisation du checkpoint existant du notebook.
    Sélection du run sur f1_macro du test, sans le confondre
    avec une métrique de validation.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlflow
import torch
from mlflow import MlflowClient

from src.models.train import load_params


def best_run(task: str, params: dict):

    experiment_name = (
        f"{params['mlflow']['experiment_prefix']}-{task}"
    )

    experiments = mlflow.search_experiments()

    experiment = next(
        (e for e in experiments if e.name == experiment_name),
        None
    )

    if experiment is None:
        raise SystemExit(
            f"Expérience introuvable : {experiment_name}"
        )

    if task == "skin_problem":

        # Modèle importé du notebook, sans réentraînement.
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=(
                "tags.task = 'skin_problem' "
                "and tags.source = 'existing_checkpoint'"
            ),
            order_by=["metrics.f1_macro DESC"],
            max_results=100,
        )

        metric = "metrics.f1_macro"

        if runs.empty:
            raise SystemExit(
                "Aucun checkpoint existant enregistré. "
                "Lance d'abord log_existing.py."
            )

    else:

        # Skin type : sélection sur la validation.
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="tags.source = 'train'",
            order_by=["metrics.val_f1_best DESC"],
            max_results=100,
        )

        metric = "metrics.val_f1_best"

        if runs.empty:
            raise SystemExit(
                "Aucun run d'entraînement trouvé pour skin_type."
            )

    if metric not in runs.columns:
        raise SystemExit(
            f"Métrique {metric} introuvable. "
            f"Colonnes disponibles : {list(runs.columns)}"
        )

    runs = runs.dropna(subset=[metric])

    if runs.empty:
        raise SystemExit(
            f"Aucun run avec une métrique valide : {metric}"
        )

    return runs.iloc[0], metric


def export_backend(run_id: str, task: str, out_dir: Path):

    out_dir.mkdir(parents=True, exist_ok=True)

    if task == "skin_type":

        local = mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path="skin_type/checkpoint"
        )

        files = list(Path(local).glob("*.pth"))

        if not files:
            raise FileNotFoundError(
                "Checkpoint skin_type introuvable dans MLflow."
            )

        shutil.copy(
            files[0],
            out_dir / "skin_type_model.pth"
        )

        print("Export skin_type terminé.")
        return

    # Récupération du checkpoint original enregistré dans MLflow.
    local_dir = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="skin_problem/checkpoint"
    )

    checkpoints = list(Path(local_dir).glob("*.pth"))

    if not checkpoints:
        raise FileNotFoundError(
            "Checkpoint skin_problem introuvable dans MLflow."
        )

    shutil.copy(
        checkpoints[0],
        out_dir / "skin_problem_classifier.pth"
    )

    # Récupération des métadonnées.
    metadata = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="skin_problem/model_metadata.json"
    )

    shutil.copy(
        metadata,
        out_dir / "skin_problem_classifier_meta.json"
    )

    print("Export skin_problem terminé.")
    print(f"Checkpoint : {out_dir / 'skin_problem_classifier.pth'}")
    print(
        f"Métadonnées : "
        f"{out_dir / 'skin_problem_classifier_meta.json'}"
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--task",
        required=True,
        choices=["skin_type", "skin_problem"]
    )

    parser.add_argument(
        "--params",
        default="params.yaml"
    )

    parser.add_argument(
        "--tracking-uri",
        default=None
    )

    parser.add_argument(
        "--promote",
        action="store_true"
    )

    parser.add_argument(
        "--export-backend",
        action="store_true"
    )

    parser.add_argument(
        "--backend-dir",
        default="backend/models"
    )

    args = parser.parse_args()

    params = load_params(args.params)

    uri = (
        args.tracking_uri
        or params["mlflow"]["tracking_uri"]
    )

    mlflow.set_tracking_uri(uri)

    client = MlflowClient()

    name = (
        f"{params['mlflow']['experiment_prefix']}-{args.task}"
    )

    # Promotion Staging -> Production.
    if args.promote:

        mv = client.get_model_version_by_alias(
            name,
            "Staging"
        )

        client.set_registered_model_alias(
            name,
            "Production",
            mv.version
        )

        print(
            f"{name} v{mv.version} : alias Production"
        )

        return

    run, metric = best_run(args.task, params)

    run_id = run["run_id"]
    score = float(run[metric])
    arch = run.get("tags.arch", "unknown")

    print("\nMeilleur run sélectionné")
    print(f"Architecture : {arch}")
    print(f"Métrique : {metric}")
    print(f"Score : {score:.4f}")
    print(f"Run ID : {run_id}")

    # Enregistrement dans le Model Registry.
    model_uri = f"runs:/{run_id}/model"

    mv = mlflow.register_model(
        model_uri=model_uri,
        name=name
    )

    client.set_registered_model_alias(
        name,
        "Staging",
        mv.version
    )

    client.set_model_version_tag(
        name,
        mv.version,
        "arch",
        arch
    )

    client.set_model_version_tag(
        name,
        mv.version,
        "selection_metric",
        metric
    )

    client.set_model_version_tag(
        name,
        mv.version,
        "selection_score",
        f"{score:.4f}"
    )

    print(
        f"\nModèle enregistré : {name} v{mv.version}"
    )

    print("Alias : Staging")

    # Export backend facultatif.
    if args.export_backend:

        export_backend(
            run_id,
            args.task,
            Path(args.backend_dir)
        )


if __name__ == "__main__":
    main()
