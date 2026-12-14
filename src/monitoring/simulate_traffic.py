"""Génère du trafic sur l'API (démo / tests de charge légers), avec ou sans drift simulé.

  python -m src.monitoring.simulate_traffic --url http://localhost:8000 --n 200
  python -m src.monitoring.simulate_traffic --n 200 --shift 0.35          # images assombries -> drift
  python -m src.monitoring.simulate_traffic --images data/splits/skin_type.csv --feedback-rate 0.3

Les images proviennent d'un CSV de splits (images réelles, split test) ou, à défaut, du générateur
synthétique. --feedback-rate envoie la vérité terrain sur /feedback (accuracy en production).
"""
from __future__ import annotations

import argparse
import io
import random
import time

import httpx
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from src.data.synthetic import LAYOUT, make_image


def _distort(img: Image.Image, shift: float, rng: random.Random) -> Image.Image:
    """shift > 0 : assombrit + dé-sature + flou léger (photos de nuit / webcam bas de gamme)."""
    if shift <= 0:
        return img
    img = ImageEnhance.Brightness(img).enhance(max(0.1, 1 - shift * rng.uniform(0.8, 1.2)))
    img = ImageEnhance.Color(img).enhance(max(0.1, 1 - shift))
    return ImageEnhance.Sharpness(img).enhance(max(0.0, 1 - shift))


def _source(images: str | None, task: str, seed: int):
    rng = np.random.default_rng(seed)
    if images:
        frame = pd.read_csv(images)
        frame = frame[frame["split"] == "test"] if "split" in frame else frame
        rows = frame[["path", "label"]].to_records(index=False)
        while True:
            path, label = rows[rng.integers(len(rows))]
            with Image.open(path) as im:
                yield im.convert("RGB"), str(label)
    classes = LAYOUT[task][1]
    while True:
        label = classes[rng.integers(len(classes))]
        yield make_image(task, label, rng), label


def run(url: str, n: int, shift: float = 0.0, images: str | None = None, task: str = "skin_type",
        feedback_rate: float = 0.0, delay: float = 0.0, seed: int = 0) -> dict:
    rnd = random.Random(seed)
    stats = {"sent": 0, "ok": 0, "errors": 0, "feedback": 0}
    gen = _source(images, task, seed)
    with httpx.Client(base_url=url, timeout=30) as client:
        for _ in range(n):
            img, label = next(gen)
            img = _distort(img, shift, rnd)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=92)
            r = client.post("/predict", files={"file": ("photo.jpg", buf.getvalue(), "image/jpeg")})
            stats["sent"] += 1
            if r.status_code == 200:
                stats["ok"] += 1
                if feedback_rate and rnd.random() < feedback_rate:
                    client.post("/feedback", json={"request_id": r.json()["request_id"], "task": task,
                                                   "true_label": label})
                    stats["feedback"] += 1
            else:
                stats["errors"] += 1
            if delay:
                time.sleep(delay)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--images", default=None, help="CSV de splits (path,label,split)")
    ap.add_argument("--task", default="skin_type", choices=["skin_type", "skin_problem"])
    ap.add_argument("--feedback-rate", type=float, default=0.0)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(run(a.url, a.n, a.shift, a.images, a.task, a.feedback_rate, a.delay, a.seed))


if __name__ == "__main__":
    main()
