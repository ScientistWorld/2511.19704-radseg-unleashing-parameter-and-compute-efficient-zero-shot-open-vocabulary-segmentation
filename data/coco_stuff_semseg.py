"""COCO-Stuff 164k semantic segmentation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IGNORE_LABEL = 255


@dataclass(frozen=True)
class CocoStuffSample:
    image_id: int
    file_name: str
    label_file: str
    height: int
    width: int


def normalize_name(name: str) -> str:
    return name.strip().lower().replace(" ", "")


def load_labels(label_path: Path = Path("data/coco_stuff_171_labels.txt")) -> list[str]:
    with label_path.open("r") as f:
        return [line.strip() for line in f if line.strip()]


def load_official_label_names(label_path: Path = Path("data/coco_stuff_labels_official.txt")) -> dict[int, str]:
    out: dict[int, str] = {}
    with label_path.open("r") as f:
        for line in f:
            if not line.strip():
                continue
            raw_idx, name = line.split(":", 1)
            out[int(raw_idx)] = name.strip()
    return out


def source_to_train_id(labels: list[str] | None = None) -> np.ndarray:
    """Map COCO-Stuff source PNG ids 0..181 to the 171-class train ids.

    The official stuff-thing PNGs use Caffe-compatible ids 0..181 plus 255
    for void. MMSeg/RADSeg evaluate the 171 semantic categories, so source
    ids whose names are not in the 171-class list are mapped to ignore.
    """

    labels = labels or load_labels()
    label_to_train = {normalize_name(name): idx for idx, name in enumerate(labels)}
    official = load_official_label_names()
    mapping = np.full(256, IGNORE_LABEL, dtype=np.uint8)
    for source_id, name in official.items():
        train_id = label_to_train.get(normalize_name(name))
        if train_id is not None:
            mapping[source_id] = train_id
    mapping[IGNORE_LABEL] = IGNORE_LABEL
    return mapping


def select_samples(
    coco_root: Path,
    stuff_root: Path,
    max_images: int,
    split: str = "val2017",
) -> list[CocoStuffSample]:
    label_dir = stuff_root / split
    image_dir = coco_root / split
    samples: list[CocoStuffSample] = []
    for label_path in sorted(label_dir.glob("*.png")):
        image_path = image_dir / f"{label_path.stem}.jpg"
        if not image_path.exists():
            continue
        with Image.open(image_path) as img:
            width, height = img.size
        image_id = int(label_path.stem)
        samples.append(
            CocoStuffSample(
                image_id=image_id,
                file_name=f"{label_path.stem}.jpg",
                label_file=f"{split}/{label_path.name}",
                height=height,
                width=width,
            )
        )
        if len(samples) >= max_images:
            break
    return samples


def semantic_mask(stuff_root: Path, sample: CocoStuffSample, mapping: np.ndarray | None = None) -> np.ndarray:
    mapping = mapping if mapping is not None else source_to_train_id()
    raw = np.array(Image.open(stuff_root / sample.label_file), dtype=np.uint8)
    return mapping[raw]
