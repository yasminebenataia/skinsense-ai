"""Chargement des modèles ONNX servis et inférence (sans PyTorch).

Chaque tâche est décrite par <model_dir>/<task>/model.onnx + model_meta.json (produits par le
stage `evaluate` puis exportés depuis le Model Registry). Le rechargement à chaud (`reload`)
permet d'appliquer un rollback sans redémarrer le conteneur.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.features.preprocessing import preprocess_image, softmax

logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    task: str
    meta: dict
    session: ort.InferenceSession
    manifest: dict = field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        return list(self.meta["classes"])

    @property
    def version(self) -> str:
        return str(self.manifest.get("version", self.meta.get("model_version", "local")))

    def predict(self, image: Image.Image) -> np.ndarray:
        """Probabilités (n_classes,) — TTA miroir horizontal si le modèle a été évalué ainsi."""
        x = preprocess_image(image, int(self.meta["img_size"]), self.meta["mean"], self.meta["std"])
        name = self.session.get_inputs()[0].name
        probs = softmax(self.session.run(None, {name: x})[0])[0]
        if self.meta.get("tta_horizontal_flip"):
            flipped = np.ascontiguousarray(x[..., ::-1])
            probs = (probs + softmax(self.session.run(None, {name: flipped})[0])[0]) / 2
        return probs


class ModelStore:
    def __init__(self, model_dir: str | Path, tasks: list[str]):
        self.model_dir = Path(model_dir)
        self.tasks = tasks
        self.models: dict[str, LoadedModel] = {}
        self.errors: dict[str, str] = {}
        self._lock = threading.Lock()

    def _load_one(self, task: str) -> LoadedModel:
        folder = self.model_dir / task
        meta = json.loads((folder / "model_meta.json").read_text(encoding="utf-8"))
        manifest_file = folder / "manifest.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else {}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(str(folder / "model.onnx"), sess_options=opts,
                                       providers=["CPUExecutionProvider"])
        return LoadedModel(task, meta, session, manifest)

    def load(self) -> dict[str, str]:
        """(Re)charge toutes les tâches ; un échec garde l'ancien modèle de la tâche concernée."""
        loaded, errors = {}, {}
        for task in self.tasks:
            try:
                loaded[task] = self._load_one(task)
            except Exception as exc:  # noqa: BLE001
                errors[task] = str(exc)
                logger.error("model_load_failed", extra={"task": task, "error": str(exc)})
        with self._lock:
            self.models.update(loaded)
            self.errors = errors
        logger.info("models_loaded", extra={"versions": self.versions(), "errors": errors})
        return self.versions()

    @property
    def ready(self) -> bool:
        return all(t in self.models for t in self.tasks)

    def get(self, task: str) -> LoadedModel:
        with self._lock:
            if task not in self.models:
                raise KeyError(task)
            return self.models[task]

    def versions(self) -> dict[str, str]:
        return {t: m.version for t, m in self.models.items()}
