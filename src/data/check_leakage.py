"""Détecte une FUITE DE DONNÉES : images du test (ou de la validation) quasi identiques à des images du train.

  python -m src.data.check_leakage --task skin_problem --data-dir "C:/.../Facial Skin"

Pour chaque seuil dHash (0 = identique ... 10 = très proche), affiche combien d'images de test/val
ont un voisin dans le train. Un chiffre élevé explique des scores « trop beaux » (ex. F1 > 0.98).
Si besoin, mets group_threshold (ex. 8) dans params.yaml pour séparer les groupes de quasi-doublons.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import _dhash, load_datasets
from src.models.architecture import TASKS

THRESHOLDS = [0, 2, 4, 6, 8, 10]


def min_distances(a: np.ndarray, b: np.ndarray):
    """Pour chaque ligne de a : distance de Hamming minimale vers b (et indice du voisin)."""
    best_d = np.full(len(a), 99)
    best_j = np.zeros(len(a), dtype=int)
    for start in range(0, len(a), 256):
        d = np.count_nonzero(a[start:start + 256, None, :] != b[None, :, :], axis=2)
        best_j[start:start + 256] = d.argmin(1)
        best_d[start:start + 256] = d.min(1)
    return best_d, best_j


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--splits", default=None, help="CSV de splits existant (sinon il est recréé)")
    ap.add_argument("--dedup", action="store_true", help="applique le dédoublonnage avant le split")
    args = ap.parse_args()

    if args.splits:
        frame = pd.read_csv(args.splits)
    else:
        load_datasets(args.task, data_dir=args.data_dir, output_dir="reports/splits",
                      deduplicate=args.dedup)
        frame = pd.read_csv(f"reports/splits/{args.task}_splits.csv")

    hashes = {s: np.stack([_dhash(p) for p in g["path"]]) for s, g in frame.groupby("split")}
    train, report = hashes["train"], {}
    print(f"{args.task} : train={len(train)} val={len(hashes['val'])} test={len(hashes['test'])}\n")
    print(f"{'seuil':>6} | {'val avec voisin dans train':>28} | {'test avec voisin dans train':>29}")
    for split in ("val", "test"):
        d, j = min_distances(hashes[split], train)
        report[split] = {str(t): int((d <= t).sum()) for t in THRESHOLDS}
        if split == "test":
            sub = frame[frame["split"] == "test"].reset_index(drop=True)
            tr = frame[frame["split"] == "train"].reset_index(drop=True)
            order = np.argsort(d)[:5]
            report["closest_test_train_pairs"] = [
                {"test": sub.loc[i, "path"], "train": tr.loc[j[i], "path"], "distance": int(d[i])} for i in order
            ]
        n = len(hashes[split])
        report[f"n_{split}"] = n
    for t in THRESHOLDS:
        v, s = report["val"][str(t)], report["test"][str(t)]
        print(f"{t:>6} | {v:>10} ({100 * v / report['n_val']:5.1f} %)        | "
              f"{s:>10} ({100 * s / report['n_test']:5.1f} %)")
    Path("reports").mkdir(exist_ok=True)
    out = Path(f"reports/leakage_{args.task}.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nRapport : {out}  (paires les plus proches incluses)")
    pct = 100 * report["test"]["4"] / report["n_test"]
    if pct > 10:
        print(f"⚠ {pct:.0f} % des images de test ont un quasi-doublon dans le train (seuil 4) : "
              "les scores sont probablement trop optimistes. Utilise group_threshold dans params.yaml.")
    else:
        print("Pas de fuite évidente détectée au seuil 4 (cela ne prouve pas l'absence de fuite).")


if __name__ == "__main__":
    main()
