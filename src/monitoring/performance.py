"""Indicateurs de performance en production calculés depuis les journaux de l'API.

  python -m src.monitoring.performance [--log logs/predictions.jsonl] [--feedback logs/feedback.jsonl]

Volume, latence (p50/p95/p99), distribution des classes prédites, confiance moyenne, part de
prédictions incertaines et accuracy réelle sur les retours étiquetés (/feedback).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    out = []
    for p in sorted(path.parent.glob(path.name + "*")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def production_metrics(log_path: str | Path = "logs/predictions.jsonl",
                       feedback_path: str | Path = "logs/feedback.jsonl", low_confidence: float = 0.5) -> dict:
    preds = _read_jsonl(log_path)
    if not preds:
        return {"n_predictions": 0}
    lat = np.array([p["latency_ms"] for p in preds], dtype=float)
    out: dict = {
        "n_predictions": len(preds),
        "period": {"from": min(p["ts"] for p in preds), "to": max(p["ts"] for p in preds)},
        "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                       "p99": float(np.percentile(lat, 99)), "mean": float(lat.mean())},
        "tasks": {},
    }
    feedback = pd.DataFrame(_read_jsonl(feedback_path))
    tasks = sorted({t for p in preds for t in p.get("predictions", {})})
    for task in tasks:
        rows = [p["predictions"][task] for p in preds if task in p.get("predictions", {})]
        conf = np.array([r["confidence"] for r in rows], dtype=float)
        labels = pd.Series([r["label"] for r in rows])
        info = {
            "n": len(rows),
            "class_distribution": labels.value_counts(normalize=True).round(4).to_dict(),
            "mean_confidence": float(conf.mean()),
            "low_confidence_share": float((conf < low_confidence).mean()),
            "model_versions": sorted({str(r.get("model_version")) for r in rows}),
        }
        if not feedback.empty and "task" in feedback:
            fb = feedback[(feedback["task"] == task) & feedback["correct"].notna()]
            if len(fb):
                info["feedback_n"] = int(len(fb))
                info["live_accuracy"] = float(fb["correct"].astype(bool).mean())
        out["tasks"][task] = info
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--feedback", default="logs/feedback.jsonl")
    ap.add_argument("--output", default="reports/monitoring/production_metrics.json")
    a = ap.parse_args()
    res = production_metrics(a.log, a.feedback)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
