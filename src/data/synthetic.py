"""Jeu de données SYNTHÉTIQUE (textures de « peau » générées) pour CI, tests et démonstration.

Les vraies images (Kaggle) sont versionnées par DVC et ne peuvent pas être téléchargées en CI
sans identifiants. Ce générateur produit des images dont chaque classe a une signature visuelle
apprenable (sécheresse = texture/terne, grasse = reflets, acné = points rouges, etc.), ce qui
permet de faire tourner TOUT le pipeline (preprocess -> train -> evaluate -> API -> drift)
en quelques secondes. Ce ne sont pas des données médicales.

  python -m src.data.synthetic --out data/sample --per-class 24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 160
LAYOUT = {
    "skin_type": ("skin_type", ["dry", "normal", "oily"]),
    "skin_problem": ("skin_problem", ["acne", "pigmentation", "rougeur"]),
}


def _base_skin(rng: np.random.Generator, brightness_shift: float = 0.0) -> np.ndarray:
    tone = rng.uniform(0.45, 0.85)
    base = np.array([0.95, 0.75, 0.62]) * tone + brightness_shift
    img = np.ones((SIZE, SIZE, 3)) * base
    img += rng.normal(0, 0.02, (SIZE, SIZE, 1))  # grain
    return img


def _blobs(img, rng, n, radius, color, strength):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    for _ in range(n):
        cy, cx = rng.integers(0, SIZE, 2)
        r = rng.uniform(*radius)
        mask = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))[..., None]
        img = img * (1 - strength * mask) + np.array(color) * strength * mask
    return img


def make_image(task: str, label: str, rng: np.random.Generator, shift: float = 0.0) -> Image.Image:
    img = _base_skin(rng, shift)
    if label == "dry":
        img = img * 0.9 + img.mean(axis=2, keepdims=True) * 0.1   # terne, désaturé
        img += rng.normal(0, 0.06, (SIZE, SIZE, 1))              # texture squameuse
    elif label == "oily":
        img = _blobs(img, rng, rng.integers(6, 12), (3, 8), [1.0, 1.0, 1.0], 0.7)  # reflets
    elif label == "acne":
        img = _blobs(img, rng, rng.integers(8, 18), (1.5, 3.5), [0.75, 0.15, 0.15], 0.85)
    elif label == "pigmentation":
        img = _blobs(img, rng, rng.integers(3, 7), (6, 14), [0.45, 0.28, 0.18], 0.6)
    elif label == "rougeur":
        img = _blobs(img, rng, 2, (30, 50), [0.9, 0.3, 0.3], 0.45)
    arr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr)


def generate(out_dir: str | Path, per_class: int = 24, seed: int = 42, tasks=("skin_type", "skin_problem"),
             shift: float = 0.0) -> dict[str, Path]:
    """Crée <out>/<task>/<classe>/img_XXX.jpg et retourne le dossier racine de chaque tâche."""
    rng = np.random.default_rng(seed)
    roots = {}
    for task in tasks:
        folder, classes = LAYOUT[task]
        root = Path(out_dir) / folder
        for label in classes:
            (root / label).mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                make_image(task, label, rng, shift).save(root / label / f"img_{i:04d}.jpg", quality=92)
        roots[task] = root
    return roots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--per-class", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shift", type=float, default=0.0, help="décalage de luminosité (simulation de drift)")
    args = ap.parse_args()
    for task, root in generate(args.out, args.per_class, args.seed, shift=args.shift).items():
        print(f"{task}: {root}")


if __name__ == "__main__":
    main()
