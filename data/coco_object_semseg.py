"""COCO object semantic segmentation utilities.

The paper evaluates COCO-Stuff. This reproduction uses the already available
COCO 2017 object annotations as an accessible open-vocabulary segmentation
slice: instance masks for the same category are unioned into one semantic mask.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


@dataclass(frozen=True)
class CocoSample:
    image_id: int
    file_name: str
    height: int
    width: int


def load_instances(coco_root: Path) -> dict:
    ann_path = coco_root / "annotations" / "instances_val2017.json"
    with ann_path.open("r") as f:
        return json.load(f)


def category_maps(instances: dict) -> tuple[list[str], dict[int, int]]:
    cats = sorted(instances["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    coco_id_to_contiguous = {c["id"]: i + 1 for i, c in enumerate(cats)}
    return names, coco_id_to_contiguous


def select_samples(instances: dict, max_images: int, min_anns: int = 2) -> list[CocoSample]:
    ann_count: Dict[int, int] = {}
    for ann in instances["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        ann_count[ann["image_id"]] = ann_count.get(ann["image_id"], 0) + 1
    samples: List[CocoSample] = []
    for img in sorted(instances["images"], key=lambda x: x["id"]):
        if ann_count.get(img["id"], 0) >= min_anns:
            samples.append(CocoSample(img["id"], img["file_name"], img["height"], img["width"]))
        if len(samples) >= max_images:
            break
    return samples


def annotations_by_image(instances: dict) -> dict[int, list[dict]]:
    grouped: Dict[int, list[dict]] = {}
    for ann in instances["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        grouped.setdefault(ann["image_id"], []).append(ann)
    return grouped


def semantic_mask(sample: CocoSample, anns: Iterable[dict], coco_id_to_contiguous: dict[int, int]) -> np.ndarray:
    from pycocotools import mask as mask_utils

    label = np.zeros((sample.height, sample.width), dtype=np.uint8)
    for ann in anns:
        seg = ann.get("segmentation")
        if not seg:
            continue
        rles = mask_utils.frPyObjects(seg, sample.height, sample.width)
        rle = mask_utils.merge(rles)
        mask = mask_utils.decode(rle).astype(bool)
        label[mask] = coco_id_to_contiguous[ann["category_id"]]
    return label

