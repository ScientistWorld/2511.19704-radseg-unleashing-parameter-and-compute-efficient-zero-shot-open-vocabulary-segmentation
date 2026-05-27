"""Write lightweight diagnostics for COCO-Stuff prediction artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from data.coco_stuff_semseg import IGNORE_LABEL, CocoStuffSample, semantic_mask, source_to_train_id


def top_counts(counts: np.ndarray, labels: list[str], limit: int) -> list[dict]:
    order = np.argsort(counts)[::-1]
    out = []
    for idx in order[:limit]:
        if counts[idx] == 0:
            continue
        out.append({"class_id": int(idx), "label": labels[idx], "pixels": int(counts[idx])})
    return out


def diagnose(run_dir: Path, top_k: int) -> dict:
    with (run_dir / "manifest.json").open("r") as f:
        manifest = json.load(f)
    labels = manifest["labels"]
    stuff_root = Path(manifest["stuff_root"])
    mapping = source_to_train_id(labels)

    pred_counts = np.zeros(len(labels), dtype=np.int64)
    gt_counts = np.zeros(len(labels), dtype=np.int64)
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
        gt = semantic_mask(stuff_root, sample, mapping)
        valid = gt != IGNORE_LABEL
        pred_valid = pred[valid]
        gt_valid = gt[valid]
        pred_ids, pred_pix = np.unique(pred_valid, return_counts=True)
        gt_ids, gt_pix = np.unique(gt_valid, return_counts=True)
        pred_counts[pred_ids[(0 <= pred_ids) & (pred_ids < len(labels))]] += pred_pix[
            (0 <= pred_ids) & (pred_ids < len(labels))
        ]
        gt_counts[gt_ids] += gt_pix
        for cls_idx in range(len(labels)):
            pred_c = pred_valid == cls_idx
            gt_c = gt_valid == cls_idx
            union = np.logical_or(pred_c, gt_c).sum()
            if union:
                intersections[cls_idx] += np.logical_and(pred_c, gt_c).sum()
                unions[cls_idx] += union

    valid_classes = unions > 0
    ious = np.divide(intersections, unions, out=np.zeros(len(labels)), where=valid_classes) * 100.0
    by_iou = [
        {
            "class_id": int(idx),
            "label": labels[idx],
            "iou": float(ious[idx]),
            "gt_pixels": int(gt_counts[idx]),
            "pred_pixels": int(pred_counts[idx]),
        }
        for idx in np.argsort(ious)[::-1]
        if valid_classes[idx]
    ][:top_k]
    return {
        "run_dir": str(run_dir),
        "method": manifest["method"],
        "experiment": manifest["experiment"],
        "num_samples": len(manifest["samples"]),
        "top_predicted_classes": top_counts(pred_counts, labels, top_k),
        "top_ground_truth_classes": top_counts(gt_counts, labels, top_k),
        "top_iou_classes": by_iou,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/radseg_coco_stuff"))
    parser.add_argument("--output", type=Path, default=Path("scoring/coco_stuff_diagnostics.json"))
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    result = diagnose(args.run_dir, args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
