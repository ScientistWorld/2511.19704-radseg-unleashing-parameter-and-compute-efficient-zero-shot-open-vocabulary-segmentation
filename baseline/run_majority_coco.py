"""Write a simple non-method baseline for the COCO-object benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from data.coco_object_semseg import load_instances, select_samples


def jsonable_settings(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/majority_coco_objects"))
    parser.add_argument("--max-images", type=int, default=40)
    parser.add_argument("--class-index", type=int, default=1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    instances = load_instances(args.coco_root)
    samples = select_samples(instances, args.max_images)
    manifest = {
        "method": "majority_person",
        "experiment": "coco_objects_ovss",
        "coco_root": str(args.coco_root),
        "samples": [],
        "settings": jsonable_settings(args),
    }
    for sample in samples:
        pred = np.full((sample.height, sample.width), args.class_index, dtype=np.uint8)
        out_name = f"{sample.image_id:012d}.npz"
        np.savez_compressed(pred_dir / out_name, pred=pred)
        manifest["samples"].append(
            {
                "image_id": sample.image_id,
                "file_name": sample.file_name,
                "height": sample.height,
                "width": sample.width,
                "prediction": f"predictions/{out_name}",
            }
        )
    with (args.output_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
