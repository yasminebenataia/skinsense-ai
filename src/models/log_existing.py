
"""Évalue un checkpoint existant et enregistre le modèle dans MLflow.

Exemple :
python -m src.models.log_existing --task skin_problem \
    --checkpoint backend/models/skin_problem_classifier.pth

Aucun réentraînement n'est effectué.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from src.models.architecture import TASKS, build_model
from src.data.dataset import load_datasets, seed_everything


def evaluate_model(
    model,
    loader,
    task: str,
    device: torch.device,
    classes: list[str],
    train_targets: list[int],
):
    """Évalue le modèle sur le jeu de test."""

    model.eval()

    all_y = []
    all_pred = []
    all_probs = []

    loss_sum = 0.0
    n = 0

    counts = np.bincount(
        np.asarray(train_targets),
        minlength=len(classes)
    )

    class_weights = counts.sum() / (
        len(classes) * np.maximum(counts, 1)
    )

    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device
        )
    )

    use_tta = TASKS[task]["tta_horizontal_flip"]

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            if use_tta:
                flipped_logits = model(
                    torch.flip(images, dims=[3])
                )

                probs = (
                    torch.softmax(logits, 1)
                    + torch.softmax(flipped_logits, 1)
                ) / 2

            else:
                probs = torch.softmax(logits, 1)

            loss = criterion(logits, labels)

            pred = probs.argmax(1)

            loss_sum += loss.item() * labels.size(0)
            n += labels.size(0)

            all_y.extend(labels.cpu().numpy().tolist())
            all_pred.extend(pred.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.asarray(all_y)
    y_pred = np.asarray(all_pred)
    probabilities = np.asarray(all_probs)

    return {
        "loss": loss_sum / max(n, 1),

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "f1_macro": f1_score(
            y_true, y_pred, average="macro"
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": probabilities,

        "report": classification_report(
            y_true,
            y_pred,
            target_names=classes,
            output_dict=True,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(classes)))
        ),
    }


def run(
    task: str,
    checkpoint: str,
    data_dir: str | None,
    experiment: str,
    tracking_uri: str | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
):

    seed_everything(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = Path(checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {checkpoint_path.resolve()}"
        )

    print(f"Chargement du checkpoint : {checkpoint_path}")
    print(f"Device : {device}")

    # Chargement des datasets : aucune phase d'entraînement.
    datasets = load_datasets(
        task,
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers
    )

    # Chargement du modèle existant.
    model, meta = build_model(
        task,
        checkpoint_path=str(checkpoint_path)
    )

    model.to(device).eval()

    train_targets = datasets["frames"]["train"]["label"].map(
        {
            name: i
            for i, name in enumerate(meta["classes"])
        }
    ).astype(int).tolist()

    print(f"Architecture : {meta['model_name']}")
    print("Évaluation sur le jeu de test...")

    metrics = evaluate_model(
        model,
        datasets["test"],
        task,
        device,
        meta["classes"],
        train_targets
    )

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment)

    run_name = (
        f"{task}-{meta['model_name']}-existing-checkpoint"
    )

    with mlflow.start_run(run_name=run_name) as active_run:

        # Identification du run.
        mlflow.set_tags({
            "task": task,
            "source": "existing_checkpoint",
            "arch": meta["model_name"],
            "checkpoint_source": "notebook",
            "evaluation_split": "test",
        })

        # Paramètres.
        mlflow.log_params({
            "task": task,
            "architecture": meta["model_name"],
            "checkpoint": str(checkpoint_path.resolve()),
            "img_size": meta["img_size"],
            "seed": 42,
            "classes": ",".join(meta["classes"]),
            "tta_horizontal_flip": meta["tta_horizontal_flip"],
            "train_size": len(datasets["frames"]["train"]),
            "validation_size": len(datasets["frames"]["val"]),
            "test_size": len(datasets["frames"]["test"]),
            "normalization_mean": str(meta["mean"]),
            "normalization_std": str(meta["std"]),
        })

        # Métriques réellement calculées sur le test.
        mlflow.log_metrics({
            key: float(metrics[key])
            for key in [
                "loss",
                "accuracy",
                "f1_macro",
                "precision_macro",
                "recall_macro",
            ]
        })

        # Répertoire temporaire pour les artefacts.
        artifacts = Path("artifacts") / task
        artifacts.mkdir(parents=True, exist_ok=True)

        # Rapport de classification.
        (artifacts / "classification_report.json").write_text(
            json.dumps(
                metrics["report"],
                indent=2
            ),
            encoding="utf-8"
        )

        # Matrice de confusion.
        np.savetxt(
            artifacts / "confusion_matrix.csv",
            metrics["confusion_matrix"],
            delimiter=",",
            fmt="%d"
        )

        # Classes.
        (artifacts / "classes.json").write_text(
            json.dumps(
                meta["classes"],
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        # Métadonnées du modèle.
        mlflow.log_dict(
            meta,
            artifact_file=f"{task}/model_metadata.json"
        )

        # Enregistrement des artefacts.
        mlflow.log_artifacts(
            str(artifacts),
            artifact_path=task
        )

        # Copie du checkpoint original.
        mlflow.log_artifact(
            str(checkpoint_path),
            artifact_path=f"{task}/checkpoint"
        )

        # Enregistrement du modèle PyTorch.
        model_info = mlflow.pytorch.log_model(
            pytorch_model=model.cpu().eval(),
            artifact_path="model",
            serialization_format="pickle",
        )

        print("\nEnregistrement MLflow terminé.")
        print(f"Run ID : {active_run.info.run_id}")
        print(f"Model URI : {model_info.model_uri}")
        print(f"Architecture : {meta['model_name']}")

    print("\nRésultats de l'évaluation TEST")

    for key in [
        "loss",
        "accuracy",
        "f1_macro",
        "precision_macro",
        "recall_macro"
    ]:
        print(f"{key}: {metrics[key]:.4f}")

    print("\nMatrice de confusion:")
    print(metrics["confusion_matrix"])

    return metrics


def main():

    parser = argparse.ArgumentParser(
        description="Enregistrement d'un checkpoint existant dans MLflow."
    )

    parser.add_argument(
        "--task",
        choices=list(TASKS),
        required=True
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Chemin du fichier .pth existant"
    )

    parser.add_argument(
        "--data-dir",
        default=None
    )

    parser.add_argument(
        "--experiment",
        default="skin-classification"
    )

    parser.add_argument(
        "--tracking-uri",
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0
    )

    args = parser.parse_args()

    run(
        task=args.task,
        checkpoint=args.checkpoint,
        data_dir=args.data_dir,
        experiment=args.experiment,
        tracking_uri=args.tracking_uri,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )


if __name__ == "__main__":
    main()
