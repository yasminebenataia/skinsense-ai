import json
import time
from functools import lru_cache
from pathlib import Path

import timm
import torch
import torchvision.transforms as T
from PIL import Image

from .metrics import record_request

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def _transform(size, mean, std):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])


class Predictor:
    def __init__(self):
        # Modèle type de peau
        ck = torch.load(MODELS_DIR / "skin_type_model.pth", map_location="cpu")
        self.type_classes = ck["classes"]
        self.type_model = timm.create_model(
            ck["arch"], pretrained=False, num_classes=len(self.type_classes)
        )
        self.type_model.load_state_dict(ck["state_dict"])
        self.type_model.eval()
        self.type_tf = _transform(ck["img_size"], ck["mean"], ck["std"])

        # Modèle problèmes de peau
        meta = json.loads((MODELS_DIR / "skin_problem_classifier_meta.json").read_text())
        self.prob_classes = meta["class_names"]
        self.prob_model = timm.create_model(
            meta["model_name"], pretrained=False, num_classes=len(self.prob_classes)
        )
        prob_checkpoint = torch.load(
            MODELS_DIR / "skin_problem_classifier.pth",
            map_location="cpu",
            weights_only=False,
        )
        prob_state = (
            prob_checkpoint["state_dict"]
            if isinstance(prob_checkpoint, dict) and "state_dict" in prob_checkpoint
            else prob_checkpoint
        )
        self.prob_model.load_state_dict(prob_state)
        self.prob_model.eval()
        self.prob_tf = _transform(meta["img_size"], meta["mean"], meta["std"])

    @torch.inference_mode()
    def _probs(self, model, tf, images):
        x = torch.stack([tf(i) for i in images])
        return torch.softmax(model(x), dim=1).mean(0)  # moyenne sur toutes les photos

    def predict(self, images: list[Image.Image]) -> dict:
        started = time.perf_counter()
        try:
            t = self._probs(self.type_model, self.type_tf, images)
            p = self._probs(self.prob_model, self.prob_tf, images)
        except Exception:
            record_request((time.perf_counter() - started) * 1000, error=True)
            raise
        ti = int(t.argmax())
        result = {
            "skin_type": {
                "label": self.type_classes[ti],
                "confidence": round(float(t[ti]), 4),
                "scores": {c: round(float(v), 4) for c, v in zip(self.type_classes, t)},
            },
            "problems": sorted(
                [{"label": c, "confidence": round(float(v), 4)} for c, v in zip(self.prob_classes, p)],
                key=lambda d: d["confidence"],
                reverse=True,
            ),
        }
        record_request((time.perf_counter() - started) * 1000)
        return result


@lru_cache
def get_predictor() -> Predictor:
    return Predictor()  # chargé une seule fois, au premier appel
def models_status() -> dict:
    result = {
        "skin_type_file": (MODELS_DIR / "skin_type_model.pth").exists(),
        "skin_problem_file": (MODELS_DIR / "skin_problem_classifier.pth").exists(),
        "loaded": get_predictor.cache_info().currsize > 0,
    }
    for task in ("skin_type", "skin_problem"):
        manifest = MODELS_DIR / f"{task}_model_manifest.json"
        result[f"{task}_manifest"] = (
            json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
        )
    return result