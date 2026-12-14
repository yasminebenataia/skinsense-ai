"""Stage DVC `train` : entraînement multi-architectures + suivi MLflow.

Lit le découpage figé par le stage `preprocess` (data/splits/<task>.csv), entraîne chaque
architecture de params.yaml (baseline `simple_cnn` from scratch + modèles timm pré-entraînés),
journalise chaque run dans MLflow et écrit les sorties versionnées par DVC :
  models/<task>/model.pth            meilleur checkpoint (sélection sur la VALIDATION)
  models/<task>/train_summary.json   run MLflow, architecture et métriques du meilleur modèle
  reports/<task>/train_metrics.json  métriques DVC (dvc metrics diff)
  reports/<task>/comparison.csv      tableau comparatif des architectures

Exemples (depuis la racine du dépôt) :
  python -m src.models.train --task skin_type --arch convnext_tiny --data-dir "C:/.../skinTypeFinale"
  python -m src.models.train --task skin_problem --arch all --data-dir "C:/.../Facial Skin"
  python -m src.models.train --task skin_type --arch all --smoke --no-pretrained   # test rapide du pipeline

Chaque (tâche, architecture) = 1 run MLflow : paramètres, courbes par epoch, métriques de test,
matrice de confusion, Grad-CAM, latence, checkpoint et modèle (pour le Model Registry).
La sélection du meilleur modèle se fait sur la VALIDATION ; le test n'est utilisé qu'une fois.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.pytorch
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.dataset import build_splits, make_loaders, read_splits, seed_everything
from src.models.architecture import TASKS, create_model, head_params, set_backbone_trainable
from src.utils.config import load_params, tracking_uri  # noqa: F401  (load_params ré-exporté)
from src.utils.gradcam import save_gradcam_examples
from src.utils.lineage import lineage_tags


def setup_mlflow(exp_name: str, uri: str) -> None:
    mlflow.set_tracking_uri(uri)
    if not uri.startswith("http") and mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=Path("mlartifacts", exp_name).resolve().as_uri())
    mlflow.set_experiment(exp_name)


def load_task_splits(task: str, params: dict, args, limit: int | None) -> pd.DataFrame:
    """Découpage figé par `preprocess` ; à défaut (exécution hors DVC), recalcul déterministe."""
    splits_csv = Path(args.splits or f"data/splits/{task}.csv")
    if splits_csv.is_file():
        return read_splits(splits_csv, limit_per_class=limit, seed=params["seed"])
    dcfg = params["data"]
    print(f"[{task}] {splits_csv} absent -> split recalculé (lance `dvc repro preprocess` pour le figer)")
    splits, _ = build_splits(task, args.data_dir or dcfg["dirs"][task], dcfg["deduplicate"][task],
                             dcfg["dedup_threshold"], dcfg.get("group_threshold"), limit, params["seed"])
    return splits


def run_epoch(model, loader, criterion, device, use_amp, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    loss_sum, n, preds, ys = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
            loss = criterion(out.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
            preds.append(out.argmax(1).cpu())
            ys.append(y.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return loss_sum / n, float((preds == ys).mean()), float(f1_score(ys, preds, average="macro"))


@torch.no_grad()
def predict(model, loader, criterion, device, tta: bool):
    model.eval()
    ys, probs, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        p = torch.softmax(logits, 1)
        if tta:
            p = (p + torch.softmax(model(torch.flip(x, dims=[3])), 1)) / 2
        loss_sum += criterion(logits, y).item() * y.size(0)
        n += y.size(0)
        probs.append(p.cpu())
        ys.append(y.cpu())
    probs = torch.cat(probs).numpy()
    return torch.cat(ys).numpy(), probs.argmax(1), probs, loss_sum / n


def measure_latency_ms(model, img_size: int, runs: int = 20) -> float:
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, img_size, img_size)
    with torch.inference_mode():
        for _ in range(3):
            m(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            m(x)
    return (time.perf_counter() - t0) / runs * 1000


def plot_curves(hist: pd.DataFrame, n_head: int, title: str):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], label="val")
    ax[0].set_title(f"Loss — {title}")
    ax[1].plot(hist["epoch"], hist["train_acc"], label="train acc")
    ax[1].plot(hist["epoch"], hist["val_acc"], label="val acc")
    ax[1].plot(hist["epoch"], hist["val_f1"], "--", label="val F1 macro")
    ax[1].set_title("Accuracy / F1")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
        if n_head:
            a.axvline(n_head + 0.5, color="gray", linestyle=":")  # début du fine-tuning
    fig.tight_layout()
    return fig


def plot_confusion(cm: np.ndarray, classes: list[str], title: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def run_one(task: str, arch: str, params: dict, args) -> dict:
    cfg = {**params["train"][task]}
    dcfg = params["data"]
    if args.epochs_head is not None:
        cfg["epochs_head"] = args.epochs_head
    if args.epochs_ft is not None:
        cfg["epochs_ft"] = args.epochs_ft
    batch_size = args.batch_size or dcfg["batch_size"]
    limit = None
    if args.smoke:  # test rapide du pipeline (CI, démo) : sous-échantillon + quelques epochs
        smoke_epochs = int(params["train"].get("smoke_epochs", 3))
        cfg.update(epochs_head=min(1, cfg["epochs_head"]), epochs_ft=max(smoke_epochs - 1, 1),
                   patience=smoke_epochs)
        batch_size, limit = 8, int(params["train"].get("smoke_limit_per_class", 12))
    scratch = arch == "simple_cnn"
    if scratch:  # baseline from scratch : pas de phase « tête seule », un seul learning rate
        cfg.update(epochs_head=0, lr_backbone=cfg["lr_scratch"], head_lr_mult=1)

    seed = args.seed if args.seed is not None else params["seed"]
    seed_everything(seed)
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False. "
                "Run `nvidia-smi` and verify that PyTorch was installed with a compatible CUDA build."
            )
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(
        f"PyTorch {torch.__version__} | CUDA build {torch.version.cuda} | "
        f"device={device}" +
        (f" | GPU={torch.cuda.get_device_name(device)}" if device.type == "cuda" else "")
    )
    pretrained = (not args.no_pretrained) and bool(params["train"].get("pretrained", True)) and not scratch

    splits = load_task_splits(task, params, args, limit)
    data = make_loaders(task, splits, batch_size=batch_size,
                        num_workers=args.num_workers if args.num_workers is not None else dcfg["num_workers"],
                        augment=cfg["augment"])
    data["n_removed"] = 0
    preprocess_report = Path(f"reports/{task}/preprocess.json")
    if preprocess_report.is_file():
        data["n_removed"] = json.loads(preprocess_report.read_text(encoding="utf-8")).get("n_removed", 0)
    classes, img_size = data["classes"], data["img_size"]
    tf = data["frames"]["train"]
    counts = tf["label"].value_counts().reindex(classes).fillna(0).values.astype(float)
    class_w = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32)

    model = create_model(arch, len(classes), pretrained=pretrained, drop_rate=cfg["drop_rate"]).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    criterion = nn.CrossEntropyLoss(weight=class_w.to(device), label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    exp_name = f"{params['mlflow']['experiment_prefix']}-{task}" + ("-smoke" if args.smoke else "")
    setup_mlflow(exp_name, tracking_uri(params, args.tracking_uri))
    data_dir = args.data_dir or dcfg["dirs"][task]

    with mlflow.start_run(run_name=f"{task}-{arch}") as run:
        lineage = lineage_tags(data_dir)
        mlflow.set_tags({
            "source": "smoke" if args.smoke else "train", "task": task, "arch": arch,
            "baseline": str(scratch), **lineage, "data_version_dvc": lineage["dvc_data_version"],
            "dvc_rev": lineage["dvc_data_version"], "git_sha": lineage["git_commit"],
        })
        # Lineage données -> run (mlflow.log_input) + fichiers de reproductibilité
        mlflow.log_input(mlflow.data.from_pandas(tf[["path", "label"]], source=str(data_dir),
                                                 name=f"{task}_train", targets="label"), context="training")
        for f in ("dvc.lock", "params.yaml", f"reports/{task}/preprocess.json"):
            if Path(f).is_file():
                mlflow.log_artifact(f, "reproducibility")
        mlflow.log_params({
            "task": task, "arch": arch, "pretrained": pretrained, "seed": seed, "img_size": img_size,
            "batch_size": batch_size, **{k: v for k, v in cfg.items()},
            "deduplicate": dcfg["deduplicate"][task], "dedup_threshold": dcfg["dedup_threshold"],
            "group_threshold": dcfg.get("group_threshold"), "device": device.type, "amp": use_amp,
            "n_train": len(tf), "n_val": len(data["frames"]["val"]), "n_test": len(data["frames"]["test"]),
            "n_removed_duplicates": data["n_removed"],
            "class_counts_train": json.dumps(dict(zip(classes, counts.astype(int).tolist()))),
            "class_weights": json.dumps(dict(zip(classes, class_w.numpy().round(3).tolist()))),
            "torch": torch.__version__, "timm": timm.__version__, "params_M": round(n_params, 2),
        })

        hist, best = [], dict(f1=-1.0, loss=1e9, state=None, epoch=0)
        t0 = time.time()

        def log_epoch(phase, tr, va, lr):
            row = dict(phase=phase, epoch=len(hist) + 1, train_loss=tr[0], train_acc=tr[1],
                       val_loss=va[0], val_acc=va[1], val_f1=va[2], lr=lr)
            hist.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k not in ("phase", "epoch")}, step=row["epoch"])
            print(f"[{arch}] {phase:8s} ep{row['epoch']:02d} | train loss {tr[0]:.3f} acc {tr[1]:.3f} | "
                  f"val loss {va[0]:.3f} acc {va[1]:.3f} f1 {va[2]:.3f}")

        def keep_best(va):
            if va[2] > best["f1"] + 1e-4 or (abs(va[2] - best["f1"]) <= 1e-4 and va[0] < best["loss"]):
                best.update(f1=va[2], loss=va[0], state=copy.deepcopy(model.state_dict()), epoch=len(hist))
                return True
            return False

        # Phase 1 : backbone gelé, seule la tête est entraînée
        if cfg["epochs_head"] > 0:
            set_backbone_trainable(model, False)
            opt = torch.optim.AdamW(head_params(model), lr=cfg["lr_head"], weight_decay=cfg["weight_decay"])
            for _ in range(cfg["epochs_head"]):
                tr = run_epoch(model, data["train"], criterion, device, use_amp, opt, scaler)
                va = run_epoch(model, data["val"], criterion, device, use_amp)
                log_epoch("head", tr, va, cfg["lr_head"])
                keep_best(va)

        # Phase 2 : fine-tuning complet (learning rate plus faible sur le backbone)
        set_backbone_trainable(model, True)
        head_ids = {id(p) for p in head_params(model)}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW([
            {"params": backbone, "lr": cfg["lr_backbone"]},
            {"params": head_params(model), "lr": cfg["lr_backbone"] * cfg["head_lr_mult"]},
        ], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["epochs_ft"], 1))
        wait = 0
        for _ in range(cfg["epochs_ft"]):
            tr = run_epoch(model, data["train"], criterion, device, use_amp, opt, scaler)
            va = run_epoch(model, data["val"], criterion, device, use_amp)
            log_epoch("finetune", tr, va, opt.param_groups[0]["lr"])
            sched.step()
            wait = 0 if keep_best(va) else wait + 1
            if wait >= cfg["patience"]:
                print(f"[{arch}] early stopping")
                break

        model.load_state_dict(best["state"])
        train_time = time.time() - t0

        # Évaluation finale sur le TEST (une seule fois, meilleurs poids selon la validation)
        tta = TASKS[task]["tta_horizontal_flip"] if cfg.get("tta") is None else bool(cfg["tta"])
        y_true, y_pred, probs, test_loss = predict(model, data["test"], criterion, device, tta)
        report = classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
                                       output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        metrics = {
            "val_f1_best": best["f1"], "val_loss_best": best["loss"], "best_epoch": best["epoch"],
            "test_loss": test_loss, "test_accuracy": accuracy_score(y_true, y_pred),
            "test_f1_macro": f1_score(y_true, y_pred, average="macro"),
            "test_precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "test_recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "train_time_s": train_time, "latency_ms_cpu": measure_latency_ms(model, img_size),
            "mean_confidence_test": float(probs.max(1).mean()),
        }
        for c in classes:
            metrics[f"test_f1_{c}"] = report[c]["f1-score"]
            metrics[f"test_recall_{c}"] = report[c]["recall"]
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        # Artefacts : courbes, matrice de confusion, rapport, splits, Grad-CAM
        h = pd.DataFrame(hist)
        mlflow.log_figure(plot_curves(h, cfg["epochs_head"], arch), "plots/curves.png")
        mlflow.log_figure(plot_confusion(cm, classes, f"Test — {arch}"), "plots/confusion_matrix.png")
        plt.close("all")
        mlflow.log_dict(report, "reports/classification_report.json")
        mlflow.log_dict(classes, "reports/classes.json")
        mlflow.log_text(h.to_csv(index=False), "reports/history.csv")
        mlflow.log_text(splits.to_csv(index=False), "data/splits.csv")
        try:
            wrong = np.where(y_pred != y_true)[0]
            right = np.where(y_pred == y_true)[0]
            idx = list(right[:4]) + list(wrong[:4])
            titles = [f"OK vrai: {classes[y_true[i]]}" for i in right[:4]] + \
                     [f"ERREUR vrai: {classes[y_true[i]]}" for i in wrong[:4]]
            out = Path("reports/gradcam_examples.png")
            if save_gradcam_examples(model, data["test"].dataset, idx, classes, data["mean"], data["std"],
                                     out, device, titles):
                mlflow.log_artifact(str(out), "plots")
                out.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001  (Grad-CAM ne doit jamais faire échouer un run)
            print(f"[{arch}] Grad-CAM ignoré : {exc}")

        # Checkpoint (format attendu par le backend) + modèle MLflow (Model Registry)
        cpu_model = copy.deepcopy(model).cpu().eval()
        ckpt = Path(f"models/{task}/candidates/{arch}.pth")
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": arch, "state_dict": cpu_model.state_dict(), "classes": classes,
                    "img_size": img_size, "mean": list(data["mean"]), "std": list(data["std"]),
                    "tta": tta, "run_id": run.info.run_id}, ckpt)
        mlflow.log_artifact(str(ckpt), "checkpoint")
        example = np.random.rand(2, 3, img_size, img_size).astype("float32")  # définit la signature du modèle
        try:
            mlflow.pytorch.log_model(cpu_model, name="model", input_example=example)  # format pt2 (MLflow 3)
        except Exception as exc:  # noqa: BLE001
            print(f"[{arch}] log_model pt2 impossible ({str(exc)[:80]}) -> format pickle")
            mlflow.pytorch.log_model(cpu_model, name="model", serialization_format="pickle")

        print(f"[{arch}] val F1 {best['f1']:.3f} | TEST acc {metrics['test_accuracy']:.3f} "
              f"F1 {metrics['test_f1_macro']:.3f} | {train_time:.0f}s | run {run.info.run_id}")
        return {"arch": arch, "run_id": run.info.run_id, "params_M": round(n_params, 2),
                "checkpoint": str(ckpt), "experiment": exp_name, **metrics}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--arch", default="all", help="nom timm, 'simple_cnn', liste séparée par des virgules, ou 'all'")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--splits", default=None, help="CSV de splits (défaut : data/splits/<task>.csv)")
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--epochs-head", type=int, default=None)
    ap.add_argument("--epochs-ft", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="sans poids ImageNet (tests hors-ligne)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="dispositif d'entraînement (défaut: auto)")
    ap.add_argument("--smoke", action="store_true", help="test rapide : 12 images/classe, 3 epochs")
    args = ap.parse_args()

    params = load_params(args.params)
    args.smoke = args.smoke or bool(params["train"].get("smoke", False))
    archs = params["archs"][args.task] if args.arch == "all" else [a.strip() for a in args.arch.split(",")]
    results = []
    for arch in archs:
        try:
            results.append(run_one(args.task, arch, params, args))
        except Exception as exc:  # noqa: BLE001
            print(f"!!! {arch} a échoué : {exc}")
            if len(archs) == 1:
                raise

    if not results:
        raise SystemExit("Aucun entraînement n'a réussi.")
    table = pd.DataFrame(results).sort_values("val_f1_best", ascending=False).reset_index(drop=True)
    cols = ["arch", "params_M", "best_epoch", "val_f1_best", "test_accuracy", "test_f1_macro",
            "latency_ms_cpu", "train_time_s"]
    print("\nComparaison (triée par F1 macro de VALIDATION) :")
    print(table[cols].round(4).to_string(index=False))

    task_reports, task_models = Path(f"reports/{args.task}"), Path(f"models/{args.task}")
    task_reports.mkdir(parents=True, exist_ok=True)
    task_models.mkdir(parents=True, exist_ok=True)
    table.drop(columns=["checkpoint"]).to_csv(task_reports / "comparison.csv", index=False)
    best = table.iloc[0]
    shutil.copy2(best["checkpoint"], task_models / "model.pth")
    shutil.rmtree(task_models / "candidates", ignore_errors=True)
    summary = {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
               for k, v in best.items() if k != "checkpoint"}
    summary.update(task=args.task, smoke=args.smoke, selection_metric="val_f1_best")
    (task_models / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (task_reports / "train_metrics.json").write_text(json.dumps(
        {k: summary[k] for k in ("val_f1_best", "test_accuracy", "test_f1_macro", "latency_ms_cpu",
                                 "params_M", "train_time_s")} | {"best_arch": summary["arch"]},
        indent=2), encoding="utf-8")
    print(f"\nMeilleur (validation) : {best['arch']} -> {task_models / 'model.pth'} "
          f"(run MLflow {best['run_id']})")


if __name__ == "__main__":
    main()
