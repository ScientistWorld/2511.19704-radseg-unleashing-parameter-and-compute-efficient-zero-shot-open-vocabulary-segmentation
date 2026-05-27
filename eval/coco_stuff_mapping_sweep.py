"""Compare COCO-Stuff label-id interpretations on existing artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/user")
from data.coco_stuff_semseg import (
    IGNORE_LABEL,
    CocoStuffSample,
    semantic_mask,
    source_to_train_id,
    source_to_train_id_by_name,
)


def direct_train_id_mask(stuff_root: Path, sample: CocoStuffSample, num_labels: int) -> np.ndarray:
    raw = np.array(Image.open(stuff_root / sample.label_file), dtype=np.uint8)
    mapped = np.full(raw.shape, IGNORE_LABEL, dtype=np.uint8)
    valid = raw < num_labels
    mapped[valid] = raw[valid]
    return mapped


def score(run_dir: Path, mapping_mode: str) -> dict:
    with (run_dir / "manifest.json").open("r") as f:
        manifest = json.load(f)
    labels = manifest["labels"]
    stuff_root = Path(manifest["stuff_root"])
    train_id_mapping = source_to_train_id(labels)
    name_mapping = source_to_train_id_by_name(labels)
    intersections = np.zeros(len(labels), dtype=np.float64)
    unions = np.zeros(len(labels), dtype=np.float64)

    for item in manifest["samples"]:
        pred = np.load(run_dir / item["prediction"])["pred"]
        sample = CocoStuffSample(
            image_id=item["image_id"],
            file_name=item["file_name"],
            label_file=item["label_file"],
            height=item["height"],
            width=item["width"],
        )
        if mapping_mode == "mmdet_train_ids":
            gt = semantic_mask(stuff_root, sample, train_id_mapping)
        elif mapping_mode == "nightrome_name_ids":
            gt = semantic_mask(stuff_root, sample, name_mapping)
        elif mapping_mode == "direct_train_ids":
            gt = direct_train_id_mask(stuff_root, sample, len(labels))
        else:
            raise ValueError(mapping_mode)

        valid = gt != IGNORE_LABEL
        for cls_idx in range(len(labels)):
            pred_c = (pred == cls_idx) & valid
            gt_c = gt == cls_idx
            union = np.logical_or(pred_c, gt_c).sum()
            if union:
                intersections[cls_idx] += np.logical_and(pred_c, gt_c).sum()
                unions[cls_idx] += union

    valid_classes = unions > 0
    ious = np.divide(intersections, unions, out=np.zeros(len(labels)), where=valid_classes) * 100.0
    return {
        "mapping_mode": mapping_mode,
        "miou": float(ious[valid_classes].mean()) if valid_classes.any() else 0.0,
        "valid_classes": int(valid_classes.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/radseg_coco_stuff"))
    parser.add_argument("--output", type=Path, default=Path("scoring/coco_stuff_mapping_sweep.json"))
    args = parser.parse_args()

    result = {
        "run_dir": str(args.run_dir),
        "scores": [
            score(args.run_dir, "mmdet_train_ids"),
            score(args.run_dir, "nightrome_name_ids"),
            score(args.run_dir, "direct_train_ids"),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
