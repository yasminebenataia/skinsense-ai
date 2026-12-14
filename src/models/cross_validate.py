"""Stage DVC `crossval` : validation croisée stratifiée (k-fold) pour comparer les backbones.

  python -m src.models.cross_validate --task skin_type

Ré-entraîner 5 réseaux complets par fold serait trop coûteux ; on applique la méthode du
*linear probe* : chaque backbone (gelé) extrait un embedding par image, puis une régression
logistique est évaluée en StratifiedKFold sur TRAIN + VAL (le TEST reste intouché).
On obtient pour chaque architecture une moyenne ± écart-type du F1 macro, ce qui mesure la
stabilité de la représentation et complète la sélection sur un seul split de validation.

Sorties : reports/<task>/cv_metrics.json (+ un run MLflow `cv-<arch>` par architecture).
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.data.dataset import SkinImageDataset, make_transforms, read_splits, seed_everything
from src.models.architecture import TASKS, create_model
from src.models.train import setup_mlflow
from src.utils.config import load_params, tracking_uri
from src.utils.lineage import lineage_tags


@torch.inference_mode()
def embed(arch: str, frame: pd.DataFrame, task: str, pretrained: bool, batch_size: int) -> np.ndarray:
    model = create_model(arch, len(TASKS[task]["classes"]), pretrained=pretrained, drop_rate=0.0).eval()
    _, eval_tf = make_transforms(task, TASKS[task]["img_size"], augment=False)
    loader = DataLoader(SkinImageDataset(frame, TASKS[task]["classes"], eval_tf), batch_size=batch_size)
    feats = []
    for x, _ in loader:
        f = model.forward_features(x)
        feats.append(f.mean(dim=(2, 3)) if f.ndim == 4 else f.mean(dim=1))
    return torch.cat(feats).numpy()


warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def cross_validate(task: str, params: dict, splits_csv: str | None = None, tracking: str | None = None,
                   log_to_mlflow: bool = True) -> dict:
    cv_cfg = params.get("cv", {})
    seed = params["seed"]
    seed_everything(seed)
    splits = read_splits(splits_csv or f"data/splits/{task}.csv",
                         limit_per_class=cv_cfg.get("max_images_per_class"), seed=seed)
    pool = splits[splits["split"].isin(["train", "val"])].reset_index(drop=True)
    y = pool["y"].to_numpy()
    folds = min(int(cv_cfg.get("folds", 5)), int(np.bincount(y).min()))
    if folds < 2:
        raise ValueError("Pas assez d'images par classe pour une validation croisée (>= 2 requis).")
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pretrained = bool(params["train"].get("pretrained", True))
    archs = cv_cfg.get("archs") or params["archs"][task]
    results: dict[str, dict] = {}

    if log_to_mlflow:
        setup_mlflow(f"{params['mlflow']['experiment_prefix']}-{task}-cv", tracking_uri(params, tracking))
    for arch in archs:
        X = embed(arch, pool, task, pretrained and arch != "simple_cnn", params["data"]["batch_size"])
        f1s, accs = [], []
        for tr, va in skf.split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=float(cv_cfg.get("C", 1.0)),
                                                                     max_iter=2000, class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[va])
            f1s.append(f1_score(y[va], pred, average="macro"))
            accs.append(accuracy_score(y[va], pred))
        res = {"cv_f1_mean": float(np.mean(f1s)), "cv_f1_std": float(np.std(f1s)),
               "cv_acc_mean": float(np.mean(accs)), "folds": folds, "fold_f1": [float(v) for v in f1s],
               "embedding_dim": int(X.shape[1]), "n_images": int(len(y))}
        results[arch] = res
        print(f"[cv {task}] {arch:24s} F1 = {res['cv_f1_mean']:.3f} ± {res['cv_f1_std']:.3f}")
        if log_to_mlflow:
            with mlflow.start_run(run_name=f"cv-{arch}"):
                mlflow.set_tags({"task": task, "arch": arch, "source": "cross_validation",
                                 **lineage_tags(params["data"]["dirs"][task])})
                mlflow.log_params({"folds": folds, "method": "linear_probe", "pretrained": pretrained,
                                   "C": cv_cfg.get("C", 1.0)})
                mlflow.log_metrics({k: v for k, v in res.items() if isinstance(v, float)})
                for i, v in enumerate(f1s):
                    mlflow.log_metric("fold_f1", v, step=i)

    best = max(results, key=lambda a: results[a]["cv_f1_mean"])
    out = {"task": task, "method": "linear_probe_stratified_kfold", "best_arch": best,
           "best_cv_f1_mean": results[best]["cv_f1_mean"], "archs": results}
    Path(f"reports/{task}").mkdir(parents=True, exist_ok=True)
    Path(f"reports/{task}/cv_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    cross_validate(args.task, load_params(args.params), args.splits, args.tracking_uri, not args.no_mlflow)


if __name__ == "__main__":
    main()
