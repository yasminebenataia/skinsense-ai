"""Descripteurs d'image légers (numpy + Pillow uniquement, importables par l'API sans torch).

Ils servent à deux choses :
  1. feature engineering de contrôle qualité (EDA, data validation) ;
  2. MONITORING : la même fonction calcule la référence (images d'entraînement, stage DVC
     `preprocess`) et les valeurs de production (chaque requête /predict) -> détection de drift
     sur des grandeurs comparables (luminosité, contraste, saturation, netteté, couleurs, taille).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

FEATURE_COLUMNS = [
    "brightness", "contrast", "saturation", "sharpness",
    "r_mean", "g_mean", "b_mean", "width", "height", "aspect_ratio",
]

_ANALYSIS_SIZE = 256


def _laplacian_var(gray: np.ndarray) -> float:
    """Variance du Laplacien (netteté) sans OpenCV."""
    g = gray.astype(np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def compute_image_stats(image: Image.Image) -> dict[str, float]:
    """Retourne un dict de FEATURE_COLUMNS (valeurs normalisées dans [0, 1] sauf taille / netteté)."""
    width, height = image.size
    rgb = image.convert("RGB")
    rgb.thumbnail((_ANALYSIS_SIZE, _ANALYSIS_SIZE))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    return {
        "brightness": float(gray.mean() / 255.0),
        "contrast": float(gray.std() / 255.0),
        "saturation": float(hsv[..., 1].mean()),
        "sharpness": _laplacian_var(gray),
        "r_mean": float(arr[..., 0].mean()),
        "g_mean": float(arr[..., 1].mean()),
        "b_mean": float(arr[..., 2].mean()),
        "width": float(width),
        "height": float(height),
        "aspect_ratio": float(width / max(height, 1)),
    }


def stats_from_path(path: str) -> dict[str, float]:
    with Image.open(path) as im:
        return compute_image_stats(im)
