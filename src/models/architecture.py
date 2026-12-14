"""Architectures des deux modèles (type de peau, problème de peau).

- TASKS / checkpoint_metadata / build_model : inchangés (chargement des checkpoints existants).
- create_model : fabrique n'importe quelle architecture pour l'ENTRAÎNEMENT
  (baseline 'simple_cnn' from scratch, ou n'importe quel nom timm : mobilenetv3_large_100,
  efficientnet_b0, resnet50, convnext_tiny...).
"""
from __future__ import annotations

import json
from pathlib import Path

import timm
import torch
import torch.nn as nn

TASKS = {
    "skin_type": {
        "checkpoint": "skin_type_model.pth",
        "model_name": "convnext_tiny",
        "classes": ["dry", "normal", "oily"],
        "img_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "tta_horizontal_flip": True,
    },
    "skin_problem": {
        "checkpoint": "skin_problem_classifier.pth",
        "model_name": "efficientnet_b2",
        "classes": ["acne", "pigmentation", "rougeur"],
        "img_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "tta_horizontal_flip": False,
    },
}


class SimpleCNN(nn.Module):
    """Baseline CNN entraîné from scratch : 4 blocs (2 conv + BN + ReLU + pooling) + GAP + Linear.

    Expose forward_features / forward_head / get_classifier comme les modèles timm,
    ce qui permet de réutiliser le même code d'entraînement et Grad-CAM.
    """

    def __init__(self, num_classes: int, drop_rate: float = 0.3, width: int = 32):
        super().__init__()
        chans = [3, width, width * 2, width * 4, width * 8]
        blocks = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            blocks += [
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(drop_rate)
        self.fc = nn.Linear(chans[-1], num_classes)

    def forward_features(self, x):
        return self.features(x)

    def forward_head(self, feats):
        return self.fc(self.drop(self.pool(feats).flatten(1)))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def get_classifier(self):
        return self.fc


def create_model(arch: str, num_classes: int, pretrained: bool = True, drop_rate: float = 0.3) -> nn.Module:
    """Modèle prêt à entraîner. 'simple_cnn' = baseline from scratch, sinon nom timm."""
    if arch == "simple_cnn":
        return SimpleCNN(num_classes, drop_rate=drop_rate)
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)


def head_params(model: nn.Module) -> list[nn.Parameter]:
    return list(model.get_classifier().parameters())


def set_backbone_trainable(model: nn.Module, flag: bool) -> None:
    head_ids = {id(p) for p in head_params(model)}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = flag


def checkpoint_metadata(checkpoint_path: str | Path, task: str) -> dict:
    """Lit les métadonnées embarquées quand elles existent, sinon celles du notebook."""
    if task not in TASKS:
        raise ValueError(f"Tâche inconnue: {task}. Choix: {list(TASKS)}")
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(TASKS[task])
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        meta["model_name"] = checkpoint.get("arch", meta["model_name"])
        meta["classes"] = list(checkpoint.get("classes", meta["classes"]))
        meta["img_size"] = int(checkpoint.get("img_size", meta["img_size"]))
        meta["mean"] = list(checkpoint.get("mean", meta["mean"]))
        meta["std"] = list(checkpoint.get("std", meta["std"]))
    else:
        # Ancien format (poids seuls) : on lit <nom>_meta.json à côté du .pth s'il existe
        meta_file = path.with_name(path.stem + "_meta.json")
        if meta_file.exists():
            j = json.loads(meta_file.read_text(encoding="utf-8"))
            meta["model_name"] = j.get("model_name", meta["model_name"])
            meta["classes"] = list(j.get("class_names", meta["classes"]))
            meta["img_size"] = int(j.get("img_size", meta["img_size"]))
            meta["mean"] = list(j.get("mean", meta["mean"]))
            meta["std"] = list(j.get("std", meta["std"]))
    return meta


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    # Ancien checkpoint skin_problem : directement un OrderedDict de poids.
    return checkpoint


def build_model(task: str, checkpoint_path: str | Path | None = None,
                pretrained: bool = False) -> tuple[torch.nn.Module, dict]:
    """Construit la famille de modèle et le nombre de sorties d'un checkpoint existant."""
    if task not in TASKS:
        raise ValueError(f"Tâche inconnue: {task}. Choix: {list(TASKS)}")
    ckpt_path = Path(checkpoint_path or TASKS[task]["checkpoint"])
    meta = checkpoint_metadata(ckpt_path, task)
    model = create_model(meta["model_name"], len(meta["classes"]), pretrained=pretrained, drop_rate=0.0)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(extract_state_dict(checkpoint), strict=True)
    return model, meta
