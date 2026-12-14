"""Composants FEATURES : descripteurs d'image, prétraitement d'inférence sans skew, stage preprocess."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.dataset import make_transforms
from src.features.image_stats import FEATURE_COLUMNS, compute_image_stats
from src.features.preprocessing import preprocess_image, softmax
from src.models.architecture import TASKS


def _img(value: int, size=(120, 90)) -> Image.Image:
    rng = np.random.default_rng(value)
    arr = np.clip(np.full((size[1], size[0], 3), value) + rng.normal(0, 10, (size[1], size[0], 3)), 0, 255)
    return Image.fromarray(arr.astype("uint8"))


def test_image_stats_columns_and_ranges():
    s = compute_image_stats(_img(128))
    assert list(s) == FEATURE_COLUMNS
    for k in ("brightness", "contrast", "saturation", "r_mean", "g_mean", "b_mean"):
        assert 0.0 <= s[k] <= 1.0
    assert s["width"] == 120 and s["height"] == 90 and s["aspect_ratio"] == pytest.approx(120 / 90)


def test_image_stats_are_monotonic():
    dark, bright = compute_image_stats(_img(40)), compute_image_stats(_img(220))
    assert bright["brightness"] > dark["brightness"]
    flat = compute_image_stats(Image.new("RGB", (64, 64), (128, 128, 128)))
    assert flat["sharpness"] == pytest.approx(0.0) and flat["contrast"] == pytest.approx(0.0)


@pytest.mark.parametrize("task", list(TASKS))
def test_serving_preprocessing_matches_training_transform(task):
    """Garantit l'absence de training/serving skew : numpy (API) == torchvision (entraînement)."""
    image = _img(150, size=(300, 260))
    meta = TASKS[task]
    _, eval_tf = make_transforms(task, meta["img_size"], augment=False)
    expected = eval_tf(image).unsqueeze(0).numpy()
    got = preprocess_image(image, meta["img_size"], meta["mean"], meta["std"])
    assert got.shape == expected.shape == (1, 3, meta["img_size"], meta["img_size"])
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_softmax_matches_torch():
    logits = np.array([[1.0, 2.0, 3.0], [-5.0, 0.0, 5.0]], dtype=np.float32)
    np.testing.assert_allclose(softmax(logits), torch.softmax(torch.from_numpy(logits), 1).numpy(), atol=1e-6)


def test_preprocess_stage_writes_versioned_outputs(tmp_path, synthetic_roots):
    from src.features.preprocess import run
    from src.utils.config import load_params

    params = load_params()
    stats = run("skin_type", params, data_dir=str(synthetic_roots["skin_type"]), out_root=tmp_path)
    splits = pd.read_csv(tmp_path / "data/splits/skin_type.csv")
    ref = pd.read_csv(tmp_path / "data/reference/skin_type_features.csv")
    report = json.loads((tmp_path / "reports/skin_type/preprocess.json").read_text())
    assert set(splits["split"]) == {"train", "val", "test"}
    assert len(ref) == (splits["split"] == "train").sum() == stats["reference_rows"]
    assert set(FEATURE_COLUMNS) <= set(ref.columns)
    assert report["n_kept"] == len(splits)
