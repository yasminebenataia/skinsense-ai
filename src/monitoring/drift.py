"""Détection de drift des données (features d'image) et des prédictions avec EvidentlyAI.

  python -m src.monitoring.drift --task skin_type [--window 500] [--push]

Référence : data/reference/<task>_features.csv (train, stage `preprocess`) et
            reports/<task>/reference_predictions.csv (prédictions du test, stage `evaluate`).
Courant   : les N dernières lignes de logs/predictions.jsonl (écrites par l'API).

Sorties   : reports/monitoring/drift_<task>_{features,predictions}.html (rapports Evidently)
            + drift_<task>.json (résumé) ;
            avec --push, gauges envoyées au Prometheus Pushgateway (alertes Grafana / Alertmanager).
Si Evidently n'est pas installé, un test KS / khi² (scipy) équivalent est utilisé.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.image_stats import FEATURE_COLUMNS
from src.utils.config import load_params

warnings.filterwarnings("ignore")
DRIFT_FEATURES = ["brightness", "contrast", "saturation", "sharpness", "r_mean", "g_mean", "b_mean"]


def load_current(log_path: str | Path, task: str, window: int | None = None) -> pd.DataFrame:
    """Lit le journal JSONL de l'API -> DataFrame [features..., prediction, confidence, ts]."""
    rows = []
    paths = sorted(Path(log_path).parent.glob(Path(log_path).name + "*"), reverse=True)  # rotations
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pred = rec.get("predictions", {}).get(task)
                if pred is None:
                    continue
                rows.append({**{k: rec["features"].get(k) for k in FEATURE_COLUMNS},
                             "prediction": pred["label"], "confidence": pred["confidence"], "ts": rec.get("ts")})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values("ts")
        if window:
            frame = frame.tail(window)
    return frame.reset_index(drop=True)


def load_reference(task: str, root: str | Path = ".") -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """(référence des features = images du TRAIN, référence des prédictions = sorties sur le TEST)."""
    root = Path(root)
    feats = root / f"data/reference/{task}_features.csv"
    preds = root / f"reports/{task}/reference_predictions.csv"
    if not feats.is_file() and not preds.is_file():
        raise FileNotFoundError(f"Aucune référence pour {task} : lance `dvc repro preprocess@{task} evaluate@{task}`.")
    feature_ref = pd.read_csv(feats) if feats.is_file() else pd.read_csv(preds)
    pred_ref = pd.read_csv(preds) if preds.is_file() else None
    return feature_ref, pred_ref


def _is_drift(method: str, value: float, threshold: float) -> bool:
    return value < threshold if "p_value" in method else value >= threshold


def _evidently(reference: pd.DataFrame, current: pd.DataFrame, num: list[str], cat: list[str],
               html_out: Path, drift_share: float) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=num, categorical_columns=cat)
    snapshot = Report([DataDriftPreset(drift_share=drift_share)], include_tests=False).run(
        Dataset.from_pandas(current[num + cat], data_definition=definition),
        Dataset.from_pandas(reference[num + cat], data_definition=definition))
    snapshot.save_html(str(html_out))
    columns = {}
    for metric in snapshot.dict()["metrics"]:
        cfg = metric.get("config", {})
        if isinstance(cfg, dict) and cfg.get("type", "").endswith("ValueDrift"):
            value, method, thr = float(metric["value"]), cfg.get("method", ""), float(cfg.get("threshold", 0.05))
            columns[cfg["column"]] = {"method": method, "score": value, "threshold": thr,
                                      "drift": _is_drift(method, value, thr)}
    return columns


def _scipy(reference: pd.DataFrame, current: pd.DataFrame, num: list[str], cat: list[str],
           p_value: float = 0.05) -> dict:
    from scipy import stats

    columns = {}
    for col in num:
        p = float(stats.ks_2samp(reference[col].dropna(), current[col].dropna()).pvalue)
        columns[col] = {"method": "K-S p_value", "score": p, "threshold": p_value, "drift": p < p_value}
    for col in cat:
        cats = sorted(set(reference[col]) | set(current[col]))
        ref_counts = reference[col].value_counts().reindex(cats, fill_value=0).to_numpy() + 0.5
        cur_counts = current[col].value_counts().reindex(cats, fill_value=0).to_numpy()
        expected = ref_counts / ref_counts.sum() * cur_counts.sum()
        p = float(stats.chisquare(cur_counts, expected).pvalue)
        columns[col] = {"method": "chi2 p_value", "score": p, "threshold": p_value, "drift": p < p_value}
    return columns


def detect_drift(task: str, params: dict | None = None, log_path: str = "logs/predictions.jsonl",
                 window: int | None = 500, out_dir: str | Path = "reports/monitoring", root: str | Path = ".",
                 current: pd.DataFrame | None = None, engine: str = "auto") -> dict:
    params = params or load_params()
    mcfg = params.get("monitoring", {})
    share_thr = float(mcfg.get("drift_share_threshold", 0.3))
    min_samples = int(mcfg.get("min_samples", 30))
    reference, pred_reference = load_reference(task, root)
    current = load_current(log_path, task, window) if current is None else current
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"task": task, "ts": datetime.now(UTC).isoformat(timespec="seconds"),
               "n_reference": len(reference), "n_current": len(current), "drift_detected": False,
               "drift_share": 0.0, "share_threshold": share_thr, "columns": {}, "engine": None}
    if len(current) < min_samples:
        summary["status"] = f"insufficient_data (< {min_samples} prédictions)"
        (out_dir / f"drift_{task}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # 1) drift des DONNÉES : features d'image (référence = train)  2) drift des PRÉDICTIONS (référence = test)
    checks = [("features", reference, [c for c in DRIFT_FEATURES if c in reference and c in current], [])]
    if pred_reference is not None and "prediction" in pred_reference and "prediction" in current:
        checks.append(("predictions", pred_reference, ["confidence"] if "confidence" in pred_reference else [],
                       ["prediction"]))
    columns, used = {}, None
    for name, ref, num, cat in checks:
        res = None
        if engine in ("auto", "evidently"):
            try:
                res = _evidently(ref, current, num, cat, out_dir / f"drift_{task}_{name}.html", share_thr)
                used = "evidently"
            except ImportError:
                if engine == "evidently":
                    raise
        if res is None:
            res, used = _scipy(ref, current, num, cat), "scipy"
        columns.update(res)
    drifted = [c for c, v in columns.items() if v["drift"]]
    feature_cols = [c for c in columns if c in DRIFT_FEATURES]
    share = len([c for c in drifted if c in feature_cols]) / max(len(feature_cols), 1)
    summary.update(status="ok", engine=used, columns=columns, drifted_columns=drifted,
                   drift_share=round(share, 4),
                   drift_detected=share >= share_thr or bool(columns.get("prediction", {}).get("drift", False)),
                   prediction_drift=bool(columns.get("prediction", {}).get("drift", False)),
                   current_class_distribution=current["prediction"].value_counts(normalize=True).round(4).to_dict()
                   if "prediction" in current else {},
                   reference_class_distribution=pred_reference["prediction"].value_counts(normalize=True)
                   .round(4).to_dict() if pred_reference is not None and "prediction" in pred_reference else {},
                   current_mean_confidence=float(current["confidence"].mean()) if "confidence" in current
                   else None)
    (out_dir / f"drift_{task}.json").write_text(json.dumps(summary, indent=2, default=_np), encoding="utf-8")
    return summary


def _np(o):
    return o.item() if isinstance(o, np.generic) else str(o)


def push_metrics(summary: dict, gateway: str | None = None) -> bool:
    """Envoie les gauges de drift au Pushgateway (scrapé par Prometheus -> alerte DataDriftDetected)."""
    gateway = gateway or os.getenv("PUSHGATEWAY_URL")
    if not gateway:
        return False
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    task = summary["task"]
    Gauge("skinsense_drift_detected", "1 si drift détecté", ["task"], registry=reg).labels(task).set(
        int(summary["drift_detected"]))
    Gauge("skinsense_drift_share", "Part des colonnes en drift", ["task"], registry=reg).labels(task).set(
        summary["drift_share"])
    Gauge("skinsense_drift_samples", "Nb de prédictions analysées", ["task"], registry=reg).labels(task).set(
        summary["n_current"])
    g = Gauge("skinsense_drift_column", "1 si la colonne a dérivé", ["task", "column"], registry=reg)
    for col, res in summary.get("columns", {}).items():
        g.labels(task, col).set(int(res["drift"]))
    Gauge("skinsense_drift_last_run_timestamp", "Horodatage du dernier calcul", ["task"],
          registry=reg).labels(task).set_to_current_time()
    push_to_gateway(gateway, job=f"drift_{task}", registry=reg)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["skin_type", "skin_problem"], required=True)
    ap.add_argument("--log", default=os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--engine", choices=["auto", "evidently", "scipy"], default="auto")
    ap.add_argument("--push", action="store_true", help="envoyer les métriques au Pushgateway")
    args = ap.parse_args()
    summary = detect_drift(args.task, log_path=args.log, window=args.window, engine=args.engine)
    if args.push:
        push_metrics(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "columns"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
