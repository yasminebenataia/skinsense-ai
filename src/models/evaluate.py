"""Export ONNX et contrôle numérique PyTorch vs ONNX Runtime sur le test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.models.architecture import TASKS, build_model
from src.data.dataset import load_datasets, seed_everything


def export_and_compare(task: str, checkpoint: str, data_dir: str | None,
                       output_dir: str = "exports", batch_size: int = 32,
                       num_workers: int = 0, atol: float = 1e-4, rtol: float = 1e-3):
    try:
        import onnx  # noqa: F401
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Installe les dépendances ONNX: pip install onnx onnxruntime") from exc

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = load_datasets(
        task, data_dir=data_dir, batch_size=batch_size, num_workers=num_workers
    )
    model, meta = build_model(task, checkpoint_path=checkpoint)
    model = model.to(device).eval()

    export_dir = Path(output_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / f"{task}.onnx"
    dummy = torch.randn(1, 3, meta["img_size"], meta["img_size"], device=device)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = session.get_inputs()[0].name
    max_abs_error, sum_abs_error, elements = 0.0, 0.0, 0
    n_correct_pt, n_correct_onnx, n_samples = 0, 0, 0
    n_equal_predictions = 0

    for images, labels in datasets["test"]:
        x_np = images.numpy().astype(np.float32)
        with torch.inference_mode():
            pt_logits = model(torch.from_numpy(x_np).to(device)).cpu().numpy()
        onnx_logits = session.run(None, {input_name: x_np})[0]
        diff = np.abs(pt_logits - onnx_logits)
        max_abs_error = max(max_abs_error, float(diff.max()))
        sum_abs_error += float(diff.sum())
        elements += diff.size

        pt_pred = pt_logits.argmax(axis=1)
        onnx_pred = onnx_logits.argmax(axis=1)
        y = labels.numpy()
        n_correct_pt += int((pt_pred == y).sum())
        n_correct_onnx += int((onnx_pred == y).sum())
        n_equal_predictions += int((pt_pred == onnx_pred).sum())
        n_samples += len(y)

    mean_abs_error = sum_abs_error / max(elements, 1)
    result = {
        "task": task, "architecture": meta["model_name"], "onnx_path": str(onnx_path),
        "test_samples": n_samples,
        "pytorch_accuracy": n_correct_pt / n_samples,
        "onnx_accuracy": n_correct_onnx / n_samples,
        "prediction_agreement": n_equal_predictions / n_samples,
        "max_absolute_logit_error": max_abs_error,
        "mean_absolute_logit_error": mean_abs_error,
        "allclose": bool(np.isclose(max_abs_error, 0.0, atol=atol, rtol=rtol)),
        "atol": atol, "rtol": rtol,
    }
    (export_dir / f"{task}_onnx_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default="exports")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()
    export_and_compare(args.task, args.checkpoint, args.data_dir, args.output_dir,
                       args.batch_size, args.num_workers, args.atol, args.rtol)


if __name__ == "__main__":
    main()
