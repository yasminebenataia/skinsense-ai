"""Composants DONNÉES : résolution des dossiers, nettoyage, découpage reproductible, validation."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest
from PIL import Image

from src.data.dataset import build_splits, read_splits, remove_near_duplicates, resolve_class_dirs
from src.data.validate import validate_dataset


def test_resolve_class_dirs_aliases_and_accents(tmp_path):
    for name in ("acné", "Pigmentation", "Redness"):
        (tmp_path / "Facial Skin" / name).mkdir(parents=True)
    root, dirs = resolve_class_dirs("skin_problem", str(tmp_path))
    assert root.name == "Facial Skin"
    assert set(dirs) == {"acne", "pigmentation", "rougeur"}
    assert dirs["rougeur"].name == "Redness"


def test_resolve_class_dirs_missing_classes(tmp_path):
    (tmp_path / "dry").mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_class_dirs("skin_type", str(tmp_path))


def test_build_splits_is_deterministic_disjoint_and_stratified(synthetic_roots):
    a, stats = build_splits("skin_type", str(synthetic_roots["skin_type"]), deduplicate=False, seed=42)
    b, _ = build_splits("skin_type", str(synthetic_roots["skin_type"]), deduplicate=False, seed=42)
    pd.testing.assert_frame_equal(a, b)                       # reproductible
    sets = {s: set(a[a["split"] == s]["path"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert len(a) == stats["n_kept"] == 60
    for split in ("train", "val", "test"):                    # chaque classe dans chaque split
        assert set(a[a["split"] == split]["label"]) == {"dry", "normal", "oily"}
    assert abs(len(sets["train"]) / len(a) - 0.70) < 0.05


def test_near_duplicates_are_removed(tmp_path, synthetic_roots):
    src = synthetic_roots["skin_type"]
    shutil.copytree(src, tmp_path / "data")
    img = next((tmp_path / "data/dry").iterdir())
    shutil.copy(img, tmp_path / "data/dry/copy_identique.jpg")
    frame = pd.DataFrame({"path": [str(img), str(tmp_path / "data/dry/copy_identique.jpg")],
                          "label": ["dry", "dry"]})
    assert len(remove_near_duplicates(frame, threshold=2)) == 1
    # même image dans deux classes -> les deux sont retirées (étiquette ambiguë)
    frame.loc[1, "label"] = "oily"
    assert len(remove_near_duplicates(frame, threshold=2)) == 0


def test_read_splits_limit_per_class(tmp_path, synthetic_roots):
    splits, _ = build_splits("skin_problem", str(synthetic_roots["skin_problem"]), deduplicate=False)
    csv = tmp_path / "splits.csv"
    splits.to_csv(csv, index=False)
    small = read_splits(csv, limit_per_class=2)
    assert small.groupby(["split", "label"]).size().max() <= 2


def test_validate_dataset_ok(synthetic_roots):
    res = validate_dataset("skin_type", str(synthetic_roots["skin_type"]))
    assert res["valid"] and res["total"] == 60 and res["counts"]["oily"] == 20


def test_validate_dataset_detects_corrupted_and_tiny_images(tmp_path, synthetic_roots):
    shutil.copytree(synthetic_roots["skin_type"], tmp_path / "d")
    (tmp_path / "d/dry/corrompu.jpg").write_bytes(b"pas une image")
    Image.new("RGB", (8, 8)).save(tmp_path / "d/oily/minuscule.jpg")
    with pytest.raises(ValueError) as err:
        validate_dataset("skin_type", str(tmp_path / "d"))
    assert "corrompu.jpg" in str(err.value) and "minuscule.jpg" in str(err.value)


def test_validate_dataset_requires_min_per_class(synthetic_roots):
    with pytest.raises(ValueError):
        validate_dataset("skin_type", str(synthetic_roots["skin_type"]), min_per_class=100)
