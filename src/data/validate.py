"""Validate dataset structure and basic image quality before training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from src.data.dataset import EXTS, _collect_frame, _is_readable, resolve_class_dirs
from src.models.architecture import TASKS


def validate_dataset(task: str, data_dir: str | None = None, min_per_class: int = 2) -> dict:
    root, class_dirs = resolve_class_dirs(task, data_dir)
    frame = _collect_frame(task, data_dir)
    counts = {name: int((frame["label"] == name).sum()) for name in TASKS[task]["classes"]}
    unreadable = [path for path in frame["path"] if not _is_readable(path)]
    invalid_dimensions = []
    for path in frame["path"]:
        try:
            with Image.open(path) as image:
                if image.width < 32 or image.height < 32:
                    invalid_dimensions.append(path)
        except (OSError, ValueError):
            if path not in unreadable:
                unreadable.append(path)
    unexpected = [
        str(path)
        for directory in class_dirs.values()
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() not in EXTS
    ]
    result = {
        "task": task,
        "root": str(root),
        "classes": list(TASKS[task]["classes"]),
        "counts": counts,
        "total": len(frame),
        "unreadable": unreadable,
        "invalid_dimensions": invalid_dimensions,
        "unexpected_files": unexpected,
        "valid": (
            all(count >= min_per_class for count in counts.values())
            and not unreadable
            and not invalid_dimensions
        ),
    }
    if not result["valid"]:
        raise ValueError(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--min-per-class", type=int, default=2)
    parser.add_argument("--output", default="reports/data_validation.json")
    args = parser.parse_args()
    result = validate_dataset(args.task, args.data_dir, args.min_per_class)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
