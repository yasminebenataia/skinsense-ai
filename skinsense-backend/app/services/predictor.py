"""Chargement et inférence du CNN.

- Si MODEL_PATH existe (Keras) -> vrai type de peau.
- Si CONCERNS_MODEL_PATH existe (multi-label, 5 sorties sigmoïdes) -> vraies caractéristiques.
- Sinon : estimation SIMULÉE et déterministe (mêmes photos -> mêmes résultats),
  signalée par simulated=True pour que l'interface l'affiche.
"""
import hashlib
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import settings

log = logging.getLogger("skinsense.predictor")

SKIN_LABELS = {"oily": "Grasse", "normal": "Normale", "dry": "Sèche"}
CONCERN_IDS = ["imperfections", "texture", "rougeurs", "pigmentation", "secheresse"]
CONCERN_LABELS = {
    "imperfections": "Imperfections", "texture": "Texture irrégulière", "rougeurs": "Rougeurs",
    "pigmentation": "Pigmentation", "secheresse": "Sécheresse",
}


def _load(path: str):
    p = Path(path)
    if not p.exists():
        log.warning("Modèle introuvable : %s (mode simulé)", p)
        return None
    try:
        import tensorflow as tf  # import tardif : TensorFlow reste optionnel

        model = tf.keras.models.load_model(p)
        log.info("Modèle chargé : %s", p)
        return model
    except Exception as exc:  # noqa: BLE001
        log.warning("Échec du chargement de %s : %s (mode simulé)", p, exc)
        return None


def _batch(images: list[Image.Image]) -> np.ndarray:
    size = settings.img_size
    arr = np.stack([np.asarray(im.convert("RGB").resize((size, size)), dtype="float32") for im in images])
    return arr / 255.0 if settings.preprocess == "rescale" else arr


def _seed(images: list[Image.Image]) -> int:
    h = hashlib.sha256()
    for im in images:
        h.update(im.convert("RGB").resize((32, 32)).tobytes())
    return int.from_bytes(h.digest()[:8], "big")


class SkinPredictor:
    def __init__(self) -> None:
        self.skin_model = _load(settings.model_path)
        self.concerns_model = _load(settings.concerns_model_path)

    @property
    def status(self) -> dict:
        return {"skin_type_model": self.skin_model is not None, "concerns_model": self.concerns_model is not None}

    def predict(self, images: list[Image.Image]) -> dict:
        rng = np.random.default_rng(_seed(images))
        batch = _batch(images) if (self.skin_model or self.concerns_model) else None

        # --- type de peau ---
        if self.skin_model is not None:
            probs = np.asarray(self.skin_model.predict(batch, verbose=0)).mean(axis=0)
            idx = int(np.argmax(probs))
            sid = settings.classes[idx] if idx < len(settings.classes) else str(idx)
            conf = float(probs[idx])
            skin_sim = False
        else:
            sid = str(rng.choice(["oily", "normal", "dry"]))
            conf = float(0.55 + rng.random() * 0.3)
            skin_sim = True
        skin_type = {"id": sid, "label": SKIN_LABELS.get(sid, sid.capitalize()), "confidence": round(conf, 4)}

        # --- caractéristiques visibles ---
        if self.concerns_model is not None:
            scores = np.asarray(self.concerns_model.predict(batch, verbose=0)).mean(axis=0)
            concerns_sim = False
        else:
            scores = 0.1 + rng.random(len(CONCERN_IDS)) * 0.8
            concerns_sim = True
        concerns = [
            {"id": cid, "label": CONCERN_LABELS[cid], "score": round(float(np.clip(s, 0, 1)), 4)}
            for cid, s in zip(CONCERN_IDS, scores)
        ]
        concerns.sort(key=lambda c: c["score"], reverse=True)

        notice = None
        if skin_sim and concerns_sim:
            notice = "Mode démonstration : aucun modèle chargé côté serveur, résultats simulés."
        elif concerns_sim:
            notice = "Type de peau estimé par le CNN ; caractéristiques visibles simulées (modèle non chargé)."
        elif skin_sim:
            notice = "Caractéristiques estimées par le modèle ; type de peau simulé (modèle non chargé)."
        return {"skin_type": skin_type, "concerns": concerns, "simulated": skin_sim or concerns_sim, "notice": notice}


predictor = SkinPredictor()
