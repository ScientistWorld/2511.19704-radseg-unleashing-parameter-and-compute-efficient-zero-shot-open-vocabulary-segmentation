"""Constant-label baseline for the COCO-Stuff OVSS benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from data.coco_stuff_semseg import load_labels, select_samples


def jsonable_settings(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/constant_coco_stuff"))
    parser.add_argument("--max-images", type=int, default=40)
    parser.add_argument("--label", default="person")
    args = parser.parse_args()

    labels = load_labels()
    if args.label not in labels:
        raise ValueError(f"Unknown label {args.label!r}; expected one of the COCO-Stuff labels")
    label_idx = labels.index(args.label)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    samples = select_samples(args.coco_root, args.stuff_root, args.max_images)
    manifest = {
        "method": "constant_person",
        "experiment": "coco_stuff_ovss",
        "coco_root": str(args.coco_root),
        "stuff_root": str(args.stuff_root),
        "labels": labels,
        "samples": [],
        "settings": jsonable_settings(args),
    }
    for sample in samples:
        pred = np.full((sample.height, sample.width), label_idx, dtype=np.uint8)
        out_name = f"{sample.image_id:012d}.npz"
        np.savez_compressed(pred_dir / out_name, pred=pred)
        manifest["samples"].append(
            {
                "image_id": sample.image_id,
                "file_name": sample.file_name,
                "label_file": sample.label_file,
                "height": sample.height,
                "width": sample.width,
                "prediction": f"predictions/{out_name}",
            }
        )
    with (args.output_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
