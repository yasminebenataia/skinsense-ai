"""Composants MODÈLE : architectures, gel du backbone, checkpoints, export ONNX, Grad-CAM."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.architecture import (
    TASKS,
    build_model,
    checkpoint_metadata,
    create_model,
    head_params,
    set_backbone_trainable,
)
from src.models.evaluate import export_onnx, onnx_session
from tests.conftest import make_checkpoint


@pytest.mark.parametrize("n_classes", [2, 3])
def test_simple_cnn_forward_shape(n_classes):
    model = create_model("simple_cnn", n_classes, pretrained=False).eval()
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, n_classes)
    feats = model.forward_features(torch.randn(1, 3, 224, 224))
    assert feats.ndim == 4


def test_timm_model_without_pretrained_weights():
    model = create_model("mobilenetv3_large_100", 3, pretrained=False).eval()
    assert model(torch.randn(1, 3, 224, 224)).shape == (1, 3)


def test_backbone_freezing_only_trains_head():
    model = create_model("simple_cnn", 3, pretrained=False)
    set_backbone_trainable(model, False)
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in head_params(model)}
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_checkpoint_roundtrip(tmp_path):
    ckpt = make_checkpoint("skin_type", tmp_path / "m.pth", seed=1)
    meta = checkpoint_metadata(ckpt, "skin_type")
    assert meta["model_name"] == "simple_cnn" and meta["classes"] == TASKS["skin_type"]["classes"]
    model, _ = build_model("skin_type", ckpt)
    torch.manual_seed(1)
    reference = create_model("simple_cnn", 3, pretrained=False, drop_rate=0.0)
    for (k, a), b in zip(model.state_dict().items(), reference.state_dict().values()):
        assert torch.equal(a, b), k


def test_onnx_export_parity(tmp_path):
    ckpt = make_checkpoint("skin_problem", tmp_path / "m.pth")
    model, meta = build_model("skin_problem", ckpt)
    path = export_onnx(model, meta["img_size"], tmp_path / "model.onnx")
    sess = onnx_session(path)
    x = torch.randn(3, 3, 224, 224)                       # batch dynamique
    with torch.inference_mode():
        expected = model(x).numpy()
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    np.testing.assert_allclose(got, expected, atol=1e-4)


def test_gradcam_returns_normalized_map():
    from src.utils.gradcam import gradcam

    model = create_model("simple_cnn", 3, pretrained=False)
    cam, idx = gradcam(model, torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224) and 0 <= idx < 3
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
