"""Chargement, transformations et split reproductible des deux jeux de données.

Arborescence attendue (les noms de dossiers sont reconnus avec alias et sans accents :
'acné' -> acne, 'Redness' -> rougeur, etc.) :
  <dossier type de peau>/{dry,normal,oily}/image.jpg
  <dossier problèmes>/{acne,pigmentation,rougeur}/image.jpg

Le dossier est donné par --data-dir, ou par SKIN_TYPE_DATA_DIR / SKIN_PROBLEM_DATA_DIR / SKIN_DATA_ROOT.
La recherche descend de 2 niveaux (ex. 'Facial Skin/acné').
"""
from __future__ import annotations

import os
import random
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.models.architecture import TASKS

SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FOLDER_ALIASES = {
    "dry": "dry", "normal": "normal", "oily": "oily",
    "acne": "acne", "pigmentation": "pigmentation",
    "redness": "rougeur", "rougeur": "rougeur", "rougeurs": "rougeur",
}


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower().strip()


def _class_dirs(root: Path, task: str) -> dict[str, Path] | None:
    classes = TASKS[task]["classes"]
    found: dict[str, Path] = {}
    for d in sorted(root.iterdir()):
        if d.is_dir():
            key = FOLDER_ALIASES.get(_norm(d.name))
            if key in classes and key not in found:
                found[key] = d
    return found if len(found) == len(classes) else None


def resolve_class_dirs(task: str, data_dir: str | None = None) -> tuple[Path, dict[str, Path]]:
    if data_dir:
        start = Path(data_dir)
    else:
        env_name = "SKIN_TYPE_DATA_DIR" if task == "skin_type" else "SKIN_PROBLEM_DATA_DIR"
        value = os.getenv(env_name) or os.getenv("SKIN_DATA_ROOT")
        if not value:
            raise FileNotFoundError(
                f"Donne --data-dir (ou définis {env_name} / SKIN_DATA_ROOT) vers le dossier "
                f"contenant les sous-dossiers {TASKS[task]['classes']}."
            )
        start = Path(value)
    if not start.is_dir():
        raise FileNotFoundError(f"Dossier dataset introuvable: {start}")
    queue = [(start, 0)]
    while queue:
        folder, depth = queue.pop(0)
        dirs = _class_dirs(folder, task)
        if dirs:
            return folder, dirs
        if depth < 2:
            queue += [(d, depth + 1) for d in sorted(folder.iterdir()) if d.is_dir()]
    raise FileNotFoundError(
        f"Dossiers de classes {TASKS[task]['classes']} introuvables sous {start} (2 niveaux testés)."
    )


def resolve_data_dir(task: str, data_dir: str | None = None) -> Path:
    return resolve_class_dirs(task, data_dir)[0]


def _collect_frame(task: str, data_dir: str | None = None, limit_per_class: int | None = None) -> pd.DataFrame:
    _, dirs = resolve_class_dirs(task, data_dir)
    rows = []
    for label in TASKS[task]["classes"]:
        paths = [p for p in sorted(dirs[label].rglob("*")) if p.is_file() and p.suffix.lower() in EXTS]
        if limit_per_class:
            paths = paths[:limit_per_class]
        rows += [{"path": str(p), "label": label} for p in paths]
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"Aucune image trouvée pour {task}")
    return frame


def _is_readable(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def _dhash(path: str, size: int = 8) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


def remove_near_duplicates(frame: pd.DataFrame, threshold: int = 2) -> pd.DataFrame:
    """Règle du notebook : distance dHash <= seuil -> on garde une seule image ;
    si les étiquettes diffèrent, les deux images sont retirées."""
    if len(frame) < 2:
        return frame.reset_index(drop=True)
    hashes = np.stack([_dhash(p) for p in frame["path"]])
    labels = frame["label"].to_numpy()
    removed: set[int] = set()
    block = 512
    for start in range(0, len(frame), block):
        stop = min(start + block, len(frame))
        dist = np.count_nonzero(hashes[start:stop, None, :] != hashes[None, :, :], axis=2)
        for local_i, j in zip(*np.where(dist <= threshold)):
            i = start + int(local_i)
            j = int(j)
            if j <= i or i in removed or j in removed:
                continue
            if labels[i] != labels[j]:
                removed.update((i, j))
            else:
                removed.add(j)
    return frame.drop(index=list(removed)).reset_index(drop=True)


def near_duplicate_groups(frame: pd.DataFrame, threshold: int) -> np.ndarray:
    """Identifiant de groupe par image : images à distance dHash <= seuil (composantes connexes).
    Sert à ne JAMAIS séparer des quasi-doublons entre train / val / test (fuite de données)."""
    n = len(frame)
    hashes = np.stack([_dhash(p) for p in frame["path"]])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    block = 512
    for start in range(0, n, block):
        stop = min(start + block, n)
        dist = np.count_nonzero(hashes[start:stop, None, :] != hashes[None, :, :], axis=2)
        for local_i, j in zip(*np.where(dist <= threshold)):
            i, j = find(start + int(local_i)), find(int(j))
            if i != j:
                parent[j] = i
    return np.array([find(i) for i in range(n)])


class SkinImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, classes: list[str], transform):
        self.paths = frame["path"].tolist()
        class_to_idx = {name: i for i, name in enumerate(classes)}
        self.targets = [class_to_idx[label] for label in frame["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            image = im.convert("RGB")
            image = self.transform(image)
        return image, self.targets[index]


def make_transforms(task: str, img_size: int = 224, augment: bool | None = None):
    """augment=None : comportement des notebooks (augmentation pour skin_type, aucune pour skin_problem)."""
    mean = TASKS[task]["mean"]
    std = TASKS[task]["std"]
    if augment is None:
        augment = task == "skin_type"
    eval_tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])
    if not augment:
        return eval_tf, eval_tf
    train_tf = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        T.ToTensor(), T.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def _group_split(frame: pd.DataFrame, groups: np.ndarray, seed: int):
    """~70/15/15 stratifié, sans jamais séparer un groupe de quasi-doublons."""
    smallest = int(frame["y"].value_counts().min())
    n_splits = max(3, min(20, smallest))
    n_eval = max(1, round(0.15 * n_splits))
    folds = np.full(len(frame), -1)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(sgkf.split(frame, frame["y"], groups)):
        folds[idx] = k
    train_end = n_splits - 2 * n_eval
    return (frame[folds < train_end], frame[(folds >= train_end) & (folds < train_end + n_eval)],
            frame[folds >= train_end + n_eval])


def build_splits(task: str, data_dir: str | None = None, deduplicate: bool | None = None,
                 dedup_threshold: int = 2, group_threshold: int | None = None,
                 limit_per_class: int | None = None, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Collecte, nettoie (illisibles + quasi-doublons) et découpe ~70/15/15 de façon déterministe.

    Retourne un DataFrame [path, label, y, split] et des statistiques de préparation.
    C'est la SEULE fonction qui décide du découpage : le stage DVC `preprocess` l'écrit dans
    data/splits/<task>.csv et l'entraînement/évaluation relisent ce fichier (pas de re-split).
    """
    if task not in TASKS:
        raise ValueError(f"Tâche inconnue: {task}")
    seed_everything(seed)
    classes = TASKS[task]["classes"]
    frame = _collect_frame(task, data_dir, limit_per_class)
    n_raw = len(frame)
    frame = frame[frame["path"].map(_is_readable)].reset_index(drop=True)
    n_unreadable = n_raw - len(frame)
    do_dedup = (task == "skin_type") if deduplicate is None else bool(deduplicate)
    if do_dedup:
        frame = remove_near_duplicates(frame, dedup_threshold)
    n_removed = n_raw - len(frame)
    frame["y"] = frame["label"].map({c: i for i, c in enumerate(classes)})

    if group_threshold is not None:
        groups = near_duplicate_groups(frame, group_threshold)
        train_df, val_df, test_df = _group_split(frame, groups, seed)
    else:
        train_df, tmp_df = train_test_split(frame, test_size=0.30, stratify=frame["y"], random_state=seed)
        val_df, test_df = train_test_split(tmp_df, test_size=0.50, stratify=tmp_df["y"], random_state=seed)

    splits = pd.concat([
        train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")
    ]).reset_index(drop=True)
    stats = {
        "task": task, "n_raw": n_raw, "n_unreadable": n_unreadable, "n_removed": n_removed,
        "n_kept": len(splits), "deduplicate": do_dedup, "dedup_threshold": dedup_threshold,
        "group_threshold": group_threshold,
        "counts": {s: splits[splits["split"] == s]["label"].value_counts().reindex(classes, fill_value=0)
                   .astype(int).to_dict() for s in ("train", "val", "test")},
    }
    return splits, stats


def make_loaders(task: str, splits: pd.DataFrame, batch_size: int = 32, num_workers: int = 0,
                 augment: bool | None = None) -> dict:
    """DataLoaders train/val/test à partir d'un DataFrame de splits (colonnes path, label, split)."""
    classes = TASKS[task]["classes"]
    frames = {s: splits[splits["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    train_tf, eval_tf = make_transforms(task, TASKS[task]["img_size"], augment)
    pin = torch.cuda.is_available()
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    return {
        "train": DataLoader(SkinImageDataset(frames["train"], classes, train_tf), shuffle=True, **kw),
        "val": DataLoader(SkinImageDataset(frames["val"], classes, eval_tf), shuffle=False, **kw),
        "test": DataLoader(SkinImageDataset(frames["test"], classes, eval_tf), shuffle=False, **kw),
        "frames": frames,
        "classes": classes, "img_size": TASKS[task]["img_size"],
        "mean": TASKS[task]["mean"], "std": TASKS[task]["std"],
    }


def read_splits(splits_csv: str | Path, limit_per_class: int | None = None, seed: int = SEED) -> pd.DataFrame:
    """Relit data/splits/<task>.csv ; limit_per_class sert au mode smoke (sous-échantillon stratifié)."""
    splits = pd.read_csv(splits_csv)
    missing = [p for p in splits["path"].head(50) if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Images du fichier de splits introuvables (ex. {missing[0]}). "
                                "Relance `dvc repro preprocess` ou `dvc pull`.")
    if limit_per_class:
        splits = (splits.groupby(["split", "label"], group_keys=False)
                  .apply(lambda g: g.sample(min(len(g), limit_per_class), random_state=seed))
                  .reset_index(drop=True))
    return splits


def load_datasets(task: str, data_dir: str | None = None, batch_size: int = 32,
                  num_workers: int = 0, output_dir: str = "artifacts",
                  deduplicate: bool | None = None, dedup_threshold: int = 2,
                  group_threshold: int | None = None, augment: bool | None = None,
                  limit_per_class: int | None = None):
    """Retourne loaders train/val/test, frames et méta; split reproductible (seed=42).

    deduplicate : None = comportement historique (skin_type uniquement) ; True/False = forcé.
    group_threshold : si défini, split par GROUPES de quasi-doublons (anti-fuite renforcé).
    (API historique conservée : build_splits + make_loaders.)
    """
    splits, stats = build_splits(task, data_dir, deduplicate, dedup_threshold, group_threshold,
                                 limit_per_class)
    os.makedirs(output_dir, exist_ok=True)
    splits.to_csv(Path(output_dir) / f"{task}_splits.csv", index=False)
    out = make_loaders(task, splits, batch_size, num_workers, augment)
    out.update(n_raw=stats["n_raw"], n_removed=stats["n_removed"])
    return out
