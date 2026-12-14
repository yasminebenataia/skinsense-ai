"""Stage DVC `preprocess` : nettoyage + découpage reproductible + features de référence.

  python -m src.features.preprocess --task skin_type

Sorties (versionnées par DVC) :
  data/splits/<task>.csv              chemin, label, y, split (train/val/test) — unique source du split
  data/reference/<task>_features.csv  descripteurs d'image du TRAIN (référence du monitoring de drift)
  reports/<task>/preprocess.json      volumétrie, doublons retirés, répartition par classe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.dataset import build_splits
from src.features.image_stats import FEATURE_COLUMNS, stats_from_path
from src.models.architecture import TASKS
from src.utils.config import load_params


def reference_features(frame: pd.DataFrame, max_rows: int | None = 2000, seed: int = 42) -> pd.DataFrame:
    if max_rows and len(frame) > max_rows:
        frame = frame.sample(max_rows, random_state=seed)
    rows = []
    for path, label in zip(frame["path"], frame["label"]):
        rows.append({**stats_from_path(path), "label": label})
    return pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, "label"])


def run(task: str, params: dict, data_dir: str | None = None, out_root: str = ".") -> dict:
    dcfg = params["data"]
    splits, stats = build_splits(
        task, data_dir or dcfg["dirs"][task],
        deduplicate=dcfg["deduplicate"][task], dedup_threshold=dcfg["dedup_threshold"],
        group_threshold=dcfg.get("group_threshold"), seed=params["seed"],
    )
    root = Path(out_root)
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    (root / "data/reference").mkdir(parents=True, exist_ok=True)
    (root / f"reports/{task}").mkdir(parents=True, exist_ok=True)

    splits.to_csv(root / f"data/splits/{task}.csv", index=False)
    ref = reference_features(splits[splits["split"] == "train"],
                             params.get("monitoring", {}).get("reference_max_rows", 2000), params["seed"])
    ref.to_csv(root / f"data/reference/{task}_features.csv", index=False)
    stats["reference_rows"] = len(ref)
    stats["reference_feature_means"] = ref[FEATURE_COLUMNS].mean().round(4).to_dict()
    (root / f"reports/{task}/preprocess.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    print(json.dumps(run(args.task, load_params(args.params), args.data_dir), indent=2))


if __name__ == "__main__":
    main()
