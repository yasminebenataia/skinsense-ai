"""Prétraitement d'inférence en numpy pur (aucune dépendance torch).

Reproduit EXACTEMENT la transformation d'évaluation de l'entraînement
(`T.Resize((s, s)) -> T.ToTensor() -> T.Normalize(mean, std)` sur une image PIL) afin d'éviter
le *training/serving skew*. Un test unitaire vérifie l'égalité numérique avec torchvision.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image, img_size: int, mean: list[float], std: list[float]) -> np.ndarray:
    """PIL -> tableau float32 (1, 3, img_size, img_size) normalisé."""
    rgb = image.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
