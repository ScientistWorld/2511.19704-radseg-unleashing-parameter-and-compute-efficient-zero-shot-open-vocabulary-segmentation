"""Constant-label baseline for the gym's predictor contract.

    python3 baseline/predict_constant.py --images DIR --classes FILE --output DIR [--label person]

Assigns every pixel of every image the class named by --label.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class Predictor:
    def __init__(self, classes, label="person"):
        self.value = classes.index(label)

    def predict(self, image, output_size):
        return np.full(tuple(output_size), self.value, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--classes", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--label", default="person")
    args = ap.parse_args()

    classes = [line.strip() for line in args.classes.read_text().splitlines() if line.strip()]
    if args.label not in classes:
        raise SystemExit(f"unknown label {args.label!r}")
    value = classes.index(args.label)
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    for path in files:
        with Image.open(path) as im:
            width, height = im.size
        Image.fromarray(np.full((height, width), value, dtype=np.uint8)).save(args.output / f"{path.stem}.png")
    print(f"[predict_constant] wrote {len(files)} predictions (class {value} = {args.label})")


if __name__ == "__main__":
    main()
