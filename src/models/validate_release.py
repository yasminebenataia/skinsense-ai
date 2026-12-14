"""Validate a model artifact and its release metrics before promotion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.models.architecture import checkpoint_metadata, create_model, extract_state_dict


def validate_checkpoint(task: str, checkpoint: str, metrics_file: str | None = None,
                        min_f1: float = 0.0, max_latency_ms: float | None = None) -> dict:
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable: {path}")
    meta = checkpoint_metadata(path, task)
    checkpoint_data = torch.load(path, map_location="cpu", weights_only=False)
    model = create_model(meta["model_name"], len(meta["classes"]), pretrained=False, drop_rate=0.0)
    model.load_state_dict(extract_state_dict(checkpoint_data), strict=True)
    metrics = {}
    if metrics_file:
        metrics = json.loads(Path(metrics_file).read_text(encoding="utf-8"))
    f1 = metrics.get("val_f1_best", metrics.get("test_f1_macro"))
    if f1 is None or float(f1) < min_f1:
        raise ValueError(f"F1 insuffisant ou absent: {f1!r}, minimum={min_f1}")
    latency = metrics.get("latency_ms_cpu")
    if max_latency_ms is not None and latency is not None and float(latency) > max_latency_ms:
        raise ValueError(f"Latence excessive: {latency}ms, maximum={max_latency_ms}ms")
    return {
        "task": task,
        "checkpoint": str(path),
        "architecture": meta["model_name"],
        "classes": meta["classes"],
        "img_size": meta["img_size"],
        "metrics": metrics,
        "valid": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["skin_type", "skin_problem"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metrics")
    parser.add_argument("--min-f1", type=float, default=0.0)
    parser.add_argument("--max-latency-ms", type=float)
    parser.add_argument("--output", default="reports/release_validation.json")
    args = parser.parse_args()
    result = validate_checkpoint(args.task, args.checkpoint, args.metrics, args.min_f1, args.max_latency_ms)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
