"""Tiny RADSeg preprocessing sweep for COCO-Stuff.

The released RADSeg MMSeg wrapper disables RADIO's internal conditioner and
normalizes images in the MMSeg data preprocessor. This diagnostic compares that
path against the RADIO hub-example conditioner on the same tiny slice.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method/RADSeg-upstream")

from data.coco_stuff_semseg import IGNORE_LABEL, load_labels, select_samples, semantic_mask, source_to_train_id
from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side
from radseg.radseg import RADSegEncoder


def compute_miou(preds: list[np.ndarray], gts: list[np.ndarray], num_classes: int) -> float:
    intersections = np.zeros(num_classes, dtype=np.float64)
    unions = np.zeros(num_classes, dtype=np.float64)
    for pred, gt in zip(preds, gts):
        valid = gt != IGNORE_LABEL
        for cls_idx in range(num_classes):
            pred_c = (pred == cls_idx) & valid
            gt_c = gt == cls_idx
            union = (pred_c | gt_c).sum()
            if union:
                intersections[cls_idx] += (pred_c & gt_c).sum()
                unions[cls_idx] += union
    valid_classes = unions > 0
    ious = np.divide(intersections, unions, out=np.zeros(num_classes), where=valid_classes)
    return float(ious[valid_classes].mean() * 100.0) if valid_classes.any() else 0.0


def top_classes(preds: list[np.ndarray], labels: list[str], k: int = 8) -> list[dict]:
    counts = np.zeros(len(labels), dtype=np.int64)
    for pred in preds:
        counts += np.bincount(pred.reshape(-1), minlength=len(labels))[: len(labels)]
    order = np.argsort(counts)[::-1][:k]
    return [{"class": labels[int(i)], "pixels": int(counts[int(i)])} for i in order if counts[int(i)] > 0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radseg_preprocess_probe.json"))
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--slide-crop", type=int, default=336)
    parser.add_argument("--slide-stride", type=int, default=224)
    parser.add_argument("--prompt-denoising-thresh", type=float, default=0.0)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", "/home/user/data/downloads/torch")
    os.environ.setdefault("RADIO_REPO", "/home/user/method/RADIO-upstream")
    os.environ.setdefault("SIGLIP2_SO400M_MODEL_DIR", "/home/user/data/downloads/siglip2-so400m-patch16-naflex")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    labels = load_labels()
    samples = select_samples(args.coco_root, args.stuff_root, args.max_images)
    mapping = source_to_train_id(labels)
    gts = [semantic_mask(args.stuff_root, sample, mapping) for sample in samples]

    model = RADSegEncoder(
        model_version="c-radio_v3-b",
        lang_model="siglip2",
        predict=True,
        classes=labels,
        sam_refinement=False,
        slide_crop=args.slide_crop,
        slide_stride=args.slide_stride,
        prompt_denoising_thresh=args.prompt_denoising_thresh,
        prediction_thresh=0.0,
        amp=args.amp,
    )
    radio_preprocessor = model.model.make_preprocessor_external()

    results = {"max_images": len(samples), "shorter_side": args.shorter_side, "modes": {}}
    for mode in ("mmseg_rgb", "mmseg_bgr", "radio_external"):
        preds: list[np.ndarray] = []
        for sample in tqdm(samples, desc=f"preprocess {mode}"):
            with Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB") as img:
                x = pil_to_rgb255(img, model.device)
            x = resize_shorter_side(x, args.shorter_side)
            x = preprocess_radseg_image(x, mode, radio_preprocessor)
            with torch.inference_mode():
                _, pred = model.encode_image_to_feat_map(
                    x,
                    orig_img_size=(sample.height, sample.width),
                    return_preds=True,
                    ignore_label=False,
                )
            preds.append(pred.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8))
        results["modes"][mode] = {
            "miou": compute_miou(preds, gts, len(labels)),
            "top_predicted": top_classes(preds, labels),
        }
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
