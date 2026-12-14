"""Rapport de monitoring et de performance du modèle (Markdown + graphiques).

  python -m src.monitoring.report [--history-uri sqlite:///mlflow.db] [--out docs/monitoring_report.md]

Rassemble :
  1. performance HORS-LIGNE : comparaison des architectures (runs MLflow ou reports/<task>/comparison.csv),
     évaluation finale (reports/<task>/eval_metrics.json), validation croisée (cv_metrics.json) ;
  2. performance EN PRODUCTION : volume, latence, distribution des classes, confiance, accuracy sur retours ;
  3. DRIFT : dernier calcul Evidently par tâche (reports/monitoring/drift_<task>.json) ;
  4. état du Model Registry (alias champion / challenger) si MLflow est joignable.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.monitoring.performance import production_metrics

TASKS = ["skin_type", "skin_problem"]
COLS = ["arch", "val_f1_best", "test_accuracy", "test_f1_macro", "latency_ms_cpu"]


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def history_from_mlflow(uri: str, prefix: str = "skinsense") -> dict[str, pd.DataFrame]:
    """Meilleur run FINISHED par architecture pour chaque tâche (expériences <prefix>-<task>)."""
    import mlflow

    mlflow.set_tracking_uri(uri)
    out = {}
    for task in TASKS:
        exp = mlflow.get_experiment_by_name(f"{prefix}-{task}")
        if exp is None:
            continue
        runs = mlflow.search_runs([exp.experiment_id], filter_string="attributes.status = 'FINISHED'")
        if runs.empty or "metrics.val_f1_best" not in runs:
            continue
        runs = runs.dropna(subset=["metrics.val_f1_best"])
        runs["arch"] = runs["tags.arch"].fillna(runs["tags.mlflow.runName"].str.split("-", n=1).str[-1])
        best = runs.sort_values("metrics.val_f1_best", ascending=False).groupby("arch").head(1)
        table = pd.DataFrame({"arch": best["arch"]})
        for c in COLS[1:]:
            table[c] = best.get(f"metrics.{c}")
        out[task] = table.sort_values("val_f1_best", ascending=False).reset_index(drop=True)
    return out


def history_from_reports(root: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for task in TASKS:
        f = root / f"reports/{task}/comparison.csv"
        if f.is_file():
            df = pd.read_csv(f)
            out[task] = df[[c for c in COLS if c in df]].sort_values("val_f1_best", ascending=False)
    return out


def _md_table(df: pd.DataFrame) -> str:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.to_numpy())


def plot_comparison(tables: dict[str, pd.DataFrame], out: Path) -> Path | None:
    if not tables:
        return None
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4.0), squeeze=False)
    for ax, (task, df) in zip(axes[0], tables.items()):
        df = df.sort_values("test_f1_macro")
        ax.barh(df["arch"], df["val_f1_best"], height=0.38, label="F1 validation", color="#8fb3d9",
                align="edge")
        ax.barh(df["arch"], df["test_f1_macro"], height=-0.38, label="F1 test", color="#1f4e79", align="edge")
        ax.set_xlim(0, 1)
        ax.set_title(task)
        ax.set_xlabel("F1 macro")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_drift(drift: dict[str, dict], out: Path) -> Path | None:
    rows = [(t, c, v["score"], v["drift"]) for t, d in drift.items() for c, v in d.get("columns", {}).items()
            if "p_value" in v.get("method", "")]
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["task", "column", "p_value", "drift"])
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(df) + 1.2))
    labels = df["task"] + " · " + df["column"]
    ax.barh(labels, df["p_value"].clip(lower=1e-12).map(lambda p: -math.log10(p)),
            color=["#c0392b" if d else "#27ae60" for d in df["drift"]])
    ax.axvline(-math.log10(0.05), color="gray", linestyle="--", label="seuil p = 0.05")
    ax.set_xlabel("-log10(p-value)  (à droite du seuil = drift)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def build(root: str | Path = ".", out: str | Path = "docs/monitoring_report.md", history_uri: str | None = None,
          log: str = "logs/predictions.jsonl", feedback: str = "logs/feedback.jsonl",
          demo_note: str | None = None) -> Path:
    root, out = Path(root), Path(out)
    img = out.parent / "img"
    img.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    tables = history_from_mlflow(history_uri) if history_uri else history_from_reports(root)
    lines = [f"# Rapport de monitoring et de performance — SkinSense AI\n\n_Généré le {now} par "
             "`python -m src.monitoring.report`._\n"]
    if demo_note:
        lines.append(f"> {demo_note}\n")

    lines.append("## 1. Performance hors-ligne (sélection des modèles)\n")
    src = f"runs MLflow (`{history_uri}`)" if history_uri else "`reports/<task>/comparison.csv` (stage DVC train)"
    lines.append(f"Source : {src}. Sélection sur le **F1 macro de validation** ; le test n'est lu qu'une fois.\n")
    chart = plot_comparison(tables, img / "model_comparison.png")
    if chart:
        lines.append(f"![Comparaison des architectures]({chart.relative_to(out.parent)})\n")
    for task, df in tables.items():
        lines.append(f"### {task}\n\n{_md_table(df)}\n")
        best = df.iloc[0]
        lines.append(f"Meilleur modèle (validation) : **{best['arch']}** — F1 test {best['test_f1_macro']:.3f}, "
                     f"latence CPU {best['latency_ms_cpu']:.1f} ms.\n")
    for task in TASKS:
        ev = _read_json(root / f"reports/{task}/eval_metrics.json")
        cv = _read_json(root / f"reports/{task}/cv_metrics.json")
        if ev or cv:
            lines.append(f"### Évaluation finale et validation croisée — {task}\n")
        if ev:
            lines.append(f"- Test : accuracy {ev['test_accuracy']:.3f}, F1 macro {ev['test_f1_macro']:.3f} "
                         f"({ev['n_test']} images)\n- Parité ONNX : écart max des logits "
                         f"{ev['onnx_max_abs_logit_error']:.2e}, accord des prédictions "
                         f"{ev['onnx_prediction_agreement']:.0%} — "
                         f"latence ONNX CPU {ev['latency_ms_onnx_cpu']:.1f} ms\n")
        if cv:
            for arch, r in cv["archs"].items():
                lines.append(f"- CV {r['folds']}-fold ({arch}, linear probe) : F1 {r['cv_f1_mean']:.3f} ± "
                             f"{r['cv_f1_std']:.3f}\n")

    lines.append("\n## 2. Performance en production\n")
    prod = production_metrics(root / log, root / feedback)
    if prod.get("n_predictions"):
        lat = prod["latency_ms"]
        lines.append(f"Période : {prod['period']['from']} → {prod['period']['to']} — **{prod['n_predictions']}** "
                     f"requêtes /predict. Latence p50 {lat['p50']:.1f} ms · p95 {lat['p95']:.1f} ms · "
                     f"p99 {lat['p99']:.1f} ms.\n")
        rows = []
        for task, info in prod["tasks"].items():
            dist = ", ".join(f"{k} {v:.0%}" for k, v in info["class_distribution"].items())
            acc = f"{info['live_accuracy']:.1%} (n={info['feedback_n']})" if "live_accuracy" in info else "—"
            rows.append([task, info["n"], dist, f"{info['mean_confidence']:.3f}",
                         f"{info['low_confidence_share']:.0%}", acc, ", ".join(info["model_versions"])])
        lines.append(_md_table(pd.DataFrame(rows, columns=["tâche", "n", "classes prédites", "confiance moy.",
                                                           "incertaines", "accuracy (retours)", "versions"])) + "\n")
    else:
        lines.append("Aucune prédiction journalisée pour l'instant (`logs/predictions.jsonl`).\n")

    lines.append("\n## 3. Drift des données et des prédictions (EvidentlyAI)\n")
    drift = {t: d for t in TASKS if (d := _read_json(root / f"reports/monitoring/drift_{t}.json"))}
    if drift:
        rows = [[t, d.get("status"), d["n_current"], d["n_reference"], f"{d['drift_share']:.0%}",
                 "OUI" if d["drift_detected"] else "non", ", ".join(d.get("drifted_columns", []) or []) or "—"]
                for t, d in drift.items()]
        lines.append(_md_table(pd.DataFrame(rows, columns=["tâche", "statut", "n courant", "n référence",
                                                           "part en drift", "drift", "colonnes"])) + "\n")
        chart = plot_drift(drift, img / "drift_pvalues.png")
        if chart:
            lines.append(f"![p-values du drift]({chart.relative_to(out.parent)})\n")
        lines.append("Rapports interactifs : `reports/monitoring/drift_<task>_features.html` et "
                     "`drift_<task>_predictions.html`.\n")
    else:
        lines.append("Pas encore de calcul de drift (`make drift`).\n")

    lines.append("\n## 4. Procédure en cas d'alerte\n")
    lines.append("| Alerte | Action |\n|---|---|\n"
                 "| `DataDriftDetected` | Le flow Prefect `drift-monitoring` déclenche le CT "
                 "(workflow GitHub `ct.yml` ou "
                 "`training_flow`). Le nouveau modèle passe le model gate avant d'être promu. |\n"
                 "| `LiveAccuracyDrop` / `LowConfidenceSpike` | Comparer au champion précédent dans MLflow ; "
                 "`make rollback-model TASK=<task>` si la version actuelle régresse. |\n"
                 "| `HighErrorRate` / `SkinSenseAPIDown` | `scripts/rollback.sh image prod` (image précédente), "
                 "puis analyse des logs JSON (`docker compose logs api`). |\n")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rapport -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="docs/monitoring_report.md")
    ap.add_argument("--history-uri", default=None, help="URI MLflow des runs à comparer (ex. sqlite:///mlflow.db)")
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--feedback", default="logs/feedback.jsonl")
    ap.add_argument("--note", default=None)
    a = ap.parse_args()
    build(a.root, a.out, a.history_uri, a.log, a.feedback, a.note)


if __name__ == "__main__":
    main()
