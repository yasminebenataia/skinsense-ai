"""Stage DVC `evaluate` : évaluation finale, export ONNX et préparation de l'artefact de service.

  python -m src.models.evaluate --task skin_type

1. charge models/<task>/model.pth (meilleur modèle du stage `train`) ;
2. évalue sur le TEST (découpage figé de data/splits/<task>.csv) : accuracy, F1 macro,
   précision/rappel, F1 par classe, matrice de confusion ;
3. exporte en ONNX et vérifie la parité numérique PyTorch / ONNX Runtime ;
4. mesure la latence CPU de l'artefact servi (ONNX Runtime) ;
5. écrit models/<task>/model.onnx + model_meta.json (contrat avec l'API) et
   reports/<task>/eval_metrics.json, confusion_matrix.png, reference_predictions.csv ;
6. rattache le tout au run MLflow d'origine (artefacts `serving/`, métriques `eval_*`).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.dataset import make_loaders, read_splits, seed_everything
from src.features.image_stats import stats_from_path
from src.models.architecture import TASKS, build_model
from src.utils.config import load_params, tracking_uri
from src.utils.lineage import lineage_tags


def export_onnx(model: torch.nn.Module, img_size: int, path: Path, opset: int = 17) -> Path:
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except Exception as exc:  # noqa: BLE001  (exporteur historique retiré dans certaines versions)
        print(f"Export ONNX TorchScript impossible ({str(exc)[:80]}) -> exporteur dynamo")
        torch.onnx.export(model, (dummy,), str(path), dynamo=True, input_names=["input"],
                          output_names=["logits"], dynamic_shapes={"x": {0: torch.export.Dim("batch")}})
    return path


def onnx_session(path: Path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def onnx_latency_ms(session, img_size: int, runs: int = 20) -> float:
    x = np.random.rand(1, 3, img_size, img_size).astype(np.float32)
    name = session.get_inputs()[0].name
    for _ in range(3):
        session.run(None, {name: x})
    t0 = time.perf_counter()
    for _ in range(runs):
        session.run(None, {name: x})
    return (time.perf_counter() - t0) / runs * 1000


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def evaluate(task: str, params: dict, model_path: str | None = None, splits_csv: str | None = None,
             tracking: str | None = None, log_to_mlflow: bool = True) -> dict:
    seed_everything(params["seed"])
    model_path = Path(model_path or f"models/{task}/model.pth")
    splits_csv = Path(splits_csv or f"data/splits/{task}.csv")
    reports, models_dir = Path(f"reports/{task}"), model_path.parent
    reports.mkdir(parents=True, exist_ok=True)

    model, meta = build_model(task, model_path)
    model.eval()
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    tta = bool(ckpt.get("tta", TASKS[task]["tta_horizontal_flip"])) if isinstance(ckpt, dict) else False
    summary_file = models_dir / "train_summary.json"
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    run_id = summary.get("run_id") or (ckpt.get("run_id") if isinstance(ckpt, dict) else None)

    splits = read_splits(splits_csv)
    data = make_loaders(task, splits, batch_size=params["data"]["batch_size"], num_workers=0, augment=False)
    classes = meta["classes"]

    # 1) Évaluation PyTorch (avec TTA si configuré) + parité ONNX sur les mêmes lots
    onnx_path = export_onnx(model, meta["img_size"], models_dir / "model.onnx",
                            params.get("evaluate", {}).get("onnx_opset", 17))
    session = onnx_session(onnx_path)
    input_name = session.get_inputs()[0].name
    ys, probs, onnx_probs, max_err = [], [], [], 0.0
    with torch.inference_mode():
        for x, y in data["test"]:
            logits = model(x)
            p = torch.softmax(logits, 1)
            lo = session.run(None, {input_name: x.numpy().astype(np.float32)})[0]
            max_err = max(max_err, float(np.abs(lo - logits.numpy()).max()))
            po = _softmax(lo)
            if tta:
                xf = torch.flip(x, dims=[3])
                p = (p + torch.softmax(model(xf), 1)) / 2
                po = (po + _softmax(session.run(None, {input_name: xf.numpy()})[0])) / 2
            probs.append(p.numpy())
            onnx_probs.append(po)
            ys.append(y.numpy())
    y_true, probs, onnx_probs = np.concatenate(ys), np.concatenate(probs), np.concatenate(onnx_probs)
    y_pred, y_onnx = probs.argmax(1), onnx_probs.argmax(1)

    labels = list(range(len(classes)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "test_precision_macro": float(precision_score(y_true, y_pred, average="macro", labels=labels,
                                                      zero_division=0)),
        "test_recall_macro": float(recall_score(y_true, y_pred, average="macro", labels=labels,
                                                zero_division=0)),
        "test_mean_confidence": float(probs.max(1).mean()),
        "onnx_max_abs_logit_error": max_err,
        "onnx_prediction_agreement": float((y_pred == y_onnx).mean()),
        "onnx_accuracy": float(accuracy_score(y_true, y_onnx)),
        "latency_ms_onnx_cpu": onnx_latency_ms(session, meta["img_size"]),
        "n_test": int(len(y_true)),
    }
    for c in classes:
        metrics[f"test_f1_{c}"] = float(report[c]["f1-score"])
    atol = float(params.get("evaluate", {}).get("onnx_atol", 1e-3))
    metrics["onnx_parity_ok"] = bool(max_err <= atol and metrics["onnx_prediction_agreement"] == 1.0)

    # 2) Rapports versionnés par DVC
    plot_confusion(cm, classes, f"Test — {meta['model_name']}", reports / "confusion_matrix.png")
    (reports / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports / "eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Référence des PRÉDICTIONS (distribution des classes / confiance + features) pour le monitoring
    test_df = data["frames"]["test"]
    rows = []
    for path, true_y, pred_y, conf in zip(test_df["path"], y_true, y_pred, probs.max(1)):
        rows.append({**stats_from_path(path), "label": classes[true_y],
                     "prediction": classes[pred_y], "confidence": float(conf)})
    import pandas as pd
    pd.DataFrame(rows).to_csv(reports / "reference_predictions.csv", index=False)

    # 3) Contrat de service : model_meta.json lu par l'API (aucun torch côté serving)
    lineage = lineage_tags(params["data"]["dirs"][task])
    model_meta = {
        "task": task, "arch": meta["model_name"], "classes": classes, "img_size": meta["img_size"],
        "mean": meta["mean"], "std": meta["std"], "tta_horizontal_flip": tta,
        "input_name": input_name, "metrics": {k: metrics[k] for k in
                                              ("test_accuracy", "test_f1_macro", "latency_ms_onnx_cpu")},
        "mlflow_run_id": run_id, "git_commit": lineage["git_commit"],
        "dvc_data_version": lineage["dvc_data_version"],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_version": summary.get("model_version", "local"),
    }
    (models_dir / "model_meta.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")

    # 4) Rattachement au run MLflow d'entraînement (le Registry pourra servir ces artefacts)
    if log_to_mlflow and run_id:
        try:
            mlflow.set_tracking_uri(tracking_uri(params, tracking))
            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics({f"eval_{k}": float(v) for k, v in metrics.items()})
                mlflow.log_artifact(str(onnx_path), "serving")
                mlflow.log_artifact(str(models_dir / "model_meta.json"), "serving")
                mlflow.log_artifact(str(reports / "confusion_matrix.png"), "evaluation")
                mlflow.log_artifact(str(reports / "eval_metrics.json"), "evaluation")
        except Exception as exc:  # noqa: BLE001  (MLflow indisponible ne doit pas casser `dvc repro`)
            print(f"[evaluate] MLflow non mis à jour : {exc}")

    print(json.dumps(metrics, indent=2))
    return metrics


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--checkpoint", default=None, help="défaut : models/<task>/model.pth")
    ap.add_argument("--splits", default=None, help="défaut : data/splits/<task>.csv")
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    evaluate(args.task, load_params(args.params), args.checkpoint, args.splits, args.tracking_uri,
             not args.no_mlflow)


if __name__ == "__main__":
    main()
