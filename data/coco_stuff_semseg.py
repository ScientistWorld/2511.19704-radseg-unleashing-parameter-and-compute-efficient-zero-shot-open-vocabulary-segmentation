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
    """Map raw COCO-Stuff164k stuffthingmaps ids to 171 train ids.

    RADSeg follows MMSegmentation's COCOStuffDataset. Its dataset-preparation
    docs require converting `stuffthingmaps_trainval2017` with the OpenMMLab
    COCO-Stuff164k converter before evaluation; the converted masks use train
    ids 0..170 and 255 for ignore. This table mirrors that converter without
    materializing a second copy of the masks.
    """

    _ = labels  # The train-id table is fixed by the COCO-Stuff164k protocol.
    mapping = np.full(256, IGNORE_LABEL, dtype=np.uint8)
    cls_id_to_train_id = {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
        4: 4,
        5: 5,
        6: 6,
        7: 7,
        8: 8,
        9: 9,
        10: 10,
        12: 11,
        13: 12,
        14: 13,
        15: 14,
        16: 15,
        17: 16,
        18: 17,
        19: 18,
        20: 19,
        21: 20,
        22: 21,
        23: 22,
        24: 23,
        26: 24,
        27: 25,
        30: 26,
        31: 27,
        32: 28,
        33: 29,
        34: 30,
        35: 31,
        36: 32,
        37: 33,
        38: 34,
        39: 35,
        40: 36,
        41: 37,
        42: 38,
        43: 39,
        45: 40,
        46: 41,
        47: 42,
        48: 43,
        49: 44,
        50: 45,
        51: 46,
        52: 47,
        53: 48,
        54: 49,
        55: 50,
        56: 51,
        57: 52,
        58: 53,
        59: 54,
        60: 55,
        61: 56,
        62: 57,
        63: 58,
        64: 59,
        66: 60,
        69: 61,
        71: 62,
        72: 63,
        73: 64,
        74: 65,
        75: 66,
        76: 67,
        77: 68,
        78: 69,
        79: 70,
        80: 71,
        81: 72,
        83: 73,
        84: 74,
        85: 75,
        86: 76,
        87: 77,
        88: 78,
        89: 79,
        91: 80,
        92: 81,
        93: 82,
        94: 83,
        95: 84,
        96: 85,
        97: 86,
        98: 87,
        99: 88,
        100: 89,
        101: 90,
        102: 91,
        103: 92,
        104: 93,
        105: 94,
        106: 95,
        107: 96,
        108: 97,
        109: 98,
        110: 99,
        111: 100,
        112: 101,
        113: 102,
        114: 103,
        115: 104,
        116: 105,
        117: 106,
        118: 107,
        119: 108,
        120: 109,
        121: 110,
        122: 111,
        123: 112,
        124: 113,
        125: 114,
        126: 115,
        127: 116,
        128: 117,
        129: 118,
        130: 119,
        131: 120,
        132: 121,
        133: 122,
        134: 123,
        135: 124,
        136: 125,
        137: 126,
        138: 127,
        139: 128,
        140: 129,
        141: 130,
        142: 131,
        143: 132,
        144: 133,
        145: 134,
        146: 135,
        147: 136,
        148: 137,
        149: 138,
        150: 139,
        151: 140,
        152: 141,
        153: 142,
        154: 143,
        155: 144,
        156: 145,
        157: 146,
        158: 147,
        159: 148,
        160: 149,
        161: 150,
        162: 151,
        163: 152,
        164: 153,
        165: 154,
        166: 155,
        167: 156,
        168: 157,
        169: 158,
        170: 159,
        171: 160,
        172: 161,
        173: 162,
        174: 163,
        175: 164,
        176: 165,
        177: 166,
        178: 167,
        179: 168,
        180: 169,
        181: 170,
    }
    for source_id, train_id in cls_id_to_train_id.items():
        mapping[source_id] = train_id
    mapping[IGNORE_LABEL] = IGNORE_LABEL
    return mapping


def source_to_train_id_by_name(labels: list[str] | None = None) -> np.ndarray:
    """Historical name-based mapping kept for diagnostics."""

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
