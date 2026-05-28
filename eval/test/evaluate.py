"""Held-out test-slice scorer for COCO open-vocabulary segmentation artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

sys.path.insert(0, "/home/user")
from data.coco_object_semseg import annotations_by_image, category_maps, load_instances
from data.coco_object_semseg import semantic_mask as object_semantic_mask
from data.coco_stuff_semseg import IGNORE_LABEL, CocoStuffSample
from data.coco_stuff_semseg import semantic_mask as stuff_semantic_mask
from data.coco_stuff_semseg import source_to_train_id

SLICE = "test"
SPLIT_SALT = "researchgym-radseg-coco-v2"
TEST_BUCKETS = {4, 5, 6, 7}
NUM_BUCKETS = 10


def select_slice_samples(samples: list[dict]) -> list[dict]:
    """Use the held-out portion of a stable salted hash partition."""

    selected = []
    for item in samples:
        digest = hashlib.sha256(f"{SPLIT_SALT}:{int(item['image_id'])}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % NUM_BUCKETS
        if bucket in TEST_BUCKETS:
            selected.append(item)
    return sorted(selected, key=lambda item: int(item["image_id"]))


def resource_metrics(manifest: dict) -> dict:
    method = manifest.get("method", "")
    param_count = manifest.get("param_count_M")
    vision_models = manifest.get("vision_models")
    if param_count is None:
        if method == "radseg":
            param_count = 105.0
        elif method.startswith(("constant_", "majority_")):
            param_count = 0.0
        else:
            raise ValueError(f"{method} manifest is missing param_count_M")
    if vision_models is None:
        if method == "radseg":
            vision_models = 1
        elif method.startswith(("constant_", "majority_")):
            vision_models = 0
        else:
            raise ValueError(f"{method} manifest is missing vision_models")
    return {
        "param_count_M": float(param_count),
        "vision_models": int(vision_models),
    }


def segmentation_metrics(
    intersections: np.ndarray,
    unions: np.ndarray,
    gt_totals: np.ndarray,
    pred_totals: np.ndarray,
    correct_pixels: int,
    valid_pixels: int,
) -> dict:
    valid_iou = unions > 0
    ious = np.divide(intersections, unions, out=np.zeros_like(intersections), where=valid_iou)

    valid_recall = gt_totals > 0
    recalls = np.divide(intersections, gt_totals, out=np.zeros_like(intersections), where=valid_recall)

    valid_precision = pred_totals > 0
    precisions = np.divide(intersections, pred_totals, out=np.zeros_like(intersections), where=valid_precision)

    return {
        "miou": float(ious[valid_iou].mean() * 100.0) if valid_iou.any() else 0.0,
        "pixel_accuracy": float(correct_pixels / valid_pixels * 100.0) if valid_pixels else 0.0,
        "mean_accuracy": float(recalls[valid_recall].mean() * 100.0) if valid_recall.any() else 0.0,
        "mean_precision": float(precisions[valid_precision].mean() * 100.0) if valid_precision.any() else 0.0,
    }


def stuff_metrics(run_dir: Path, manifest: dict, samples: Iterable[dict]) -> dict:
    labels = manifest["labels"]
    stuff_root = Path(manifest["stuff_root"])
    mapping = source_to_train_id(labels)

    intersections = np.zeros(len(labels), dtype=np.float64)
    unions = np.zeros(len(labels), dtype=np.float64)
    gt_totals = np.zeros(len(labels), dtype=np.float64)
    pred_totals = np.zeros(len(labels), dtype=np.float64)
    correct_pixels = 0
    valid_pixels = 0
    for item in samples:
        pred = np.load(run_dir / item["prediction"])["pred"]
        sample = CocoStuffSample(
            image_id=item["image_id"],
            file_name=item["file_name"],
            label_file=item["label_file"],
            height=item["height"],
            width=item["width"],
        )
        gt = stuff_semantic_mask(stuff_root, sample, mapping)
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction shape {pred.shape} does not match GT {gt.shape} for {item['image_id']}")
        valid = gt != IGNORE_LABEL
        correct_pixels += int((pred[valid] == gt[valid]).sum())
        valid_pixels += int(valid.sum())
        for cls_idx in range(len(labels)):
            pred_c = (pred == cls_idx) & valid
            gt_c = gt == cls_idx
            pred_totals[cls_idx] += pred_c.sum()
            gt_totals[cls_idx] += gt_c.sum()
            union = (pred_c | gt_c).sum()
            if union:
                intersections[cls_idx] += (pred_c & gt_c).sum()
                unions[cls_idx] += union

    return segmentation_metrics(intersections, unions, gt_totals, pred_totals, correct_pixels, valid_pixels)


def object_metrics(run_dir: Path, manifest: dict, samples: Iterable[dict]) -> dict:
    coco_root = Path(manifest["coco_root"])
    instances = load_instances(coco_root)
    labels, coco_id_to_contiguous = category_maps(instances)
    grouped = annotations_by_image(instances)

    intersections = np.zeros(len(labels) + 1, dtype=np.float64)
    unions = np.zeros(len(labels) + 1, dtype=np.float64)
    gt_totals = np.zeros(len(labels) + 1, dtype=np.float64)
    pred_totals = np.zeros(len(labels) + 1, dtype=np.float64)
    correct_pixels = 0
    valid_pixels = 0
    for item in samples:
        pred = np.load(run_dir / item["prediction"])["pred"]
        sample = type("Sample", (), item)
        gt = object_semantic_mask(sample, grouped.get(item["image_id"], []), coco_id_to_contiguous)
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction shape {pred.shape} does not match GT {gt.shape} for {item['image_id']}")
        foreground = gt > 0
        correct_pixels += int((pred[foreground] == gt[foreground]).sum())
        valid_pixels += int(foreground.sum())
        for cls_idx in range(1, len(labels) + 1):
            pred_c = (pred == cls_idx) & foreground
            gt_c = gt == cls_idx
            pred_totals[cls_idx] += pred_c.sum()
            gt_totals[cls_idx] += gt_c.sum()
            union = (pred_c | gt_c).sum()
            if union:
                intersections[cls_idx] += (pred_c & gt_c).sum()
                unions[cls_idx] += union

    return segmentation_metrics(
        intersections[1:],
        unions[1:],
        gt_totals[1:],
        pred_totals[1:],
        correct_pixels,
        valid_pixels,
    )


def evaluate_run(run_dir: Path) -> tuple[str, str, dict]:
    with (run_dir / "manifest.json").open("r") as f:
        manifest = json.load(f)
    samples = select_slice_samples(manifest["samples"])
    if not samples:
        raise ValueError(f"{run_dir} has no samples for {SLICE} slice")

    experiment = manifest["experiment"]
    if experiment == "coco_stuff_ovss":
        metrics = stuff_metrics(run_dir, manifest, samples)
    elif experiment == "coco_objects_ovss":
        metrics = object_metrics(run_dir, manifest, samples)
    else:
        raise ValueError(f"Unknown experiment={experiment}")

    metrics.update(resource_metrics(manifest))
    return experiment, manifest["method"], metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    experiments: dict[str, dict] = {}
    for run_dir in args.run_dirs:
        experiment, method_name, metrics = evaluate_run(run_dir)
        exp = experiments.setdefault(
            experiment,
            {
                "_slice": SLICE,
                "_split": "held-out salted hash partition of prediction artifacts",
                "results": {},
            },
        )
        exp["results"][method_name] = metrics

    scores = {"_meta": {"slice": SLICE}, "experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
