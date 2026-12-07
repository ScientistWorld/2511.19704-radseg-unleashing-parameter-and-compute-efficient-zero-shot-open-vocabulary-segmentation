"""Probe whether COCO-Stuff prompt wording causes RADSeg class collapse.

The released RADSeg evaluator accepts a prompt file where one evaluation class
can have several comma-separated names. This diagnostic expands the compact
COCO-Stuff labels into natural-language aliases, runs the normal RADSeg image
pipeline, and aggregates alias probabilities back to the 171 train classes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method/RADSeg-upstream")

from data.coco_stuff_semseg import IGNORE_LABEL, load_labels, select_samples, semantic_mask, source_to_train_id
from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side
from radseg.radseg import RADSegEncoder


KNOWN_ALIASES = {
    "trafficlight": ["traffic light"],
    "firehydrant": ["fire hydrant"],
    "stopsign": ["stop sign"],
    "parkingmeter": ["parking meter"],
    "baseballbat": ["baseball bat"],
    "baseballglove": ["baseball glove"],
    "sportsball": ["sports ball"],
    "tennisracket": ["tennis racket"],
    "wineglass": ["wine glass"],
    "hotdog": ["hot dog"],
    "pottedplant": ["potted plant"],
    "diningtable": ["dining table"],
    "cellphone": ["cell phone"],
    "teddybear": ["teddy bear"],
    "hairdrier": ["hair drier", "hair dryer"],
    "playingfield": ["playing field"],
    "waterdrops": ["water drops"],
}


def aliases_for_label(label: str) -> list[str]:
    aliases = [label]
    aliases.extend(KNOWN_ALIASES.get(label, []))
    if "-" in label:
        parts = label.split("-")
        aliases.append(" ".join(parts))
        if parts[-1] in {"other", "stuff"} and len(parts) > 1:
            aliases.append(" ".join(parts[:-1]))
        if len(parts) == 2 and parts[-1] not in {"other", "stuff"}:
            aliases.append(f"{parts[1]} {parts[0]}")
    deduped: list[str] = []
    seen = set()
    for alias in aliases:
        alias = alias.strip()
        if alias and alias not in seen:
            seen.add(alias)
            deduped.append(alias)
    return deduped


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


def class_distribution(masks: list[np.ndarray], labels: list[str], k: int = 10) -> list[dict]:
    counts = np.zeros(len(labels), dtype=np.int64)
    for mask in masks:
        valid = mask != IGNORE_LABEL
        counts += np.bincount(mask[valid].reshape(-1), minlength=len(labels))[: len(labels)]
    order = np.argsort(counts)[::-1][:k]
    return [{"class": labels[int(i)], "pixels": int(counts[int(i)])} for i in order if counts[int(i)] > 0]


def aggregate_alias_logits(alias_probs: torch.Tensor, alias_to_class: torch.Tensor, num_classes: int, mode: str) -> torch.Tensor:
    class_probs = []
    for cls_idx in range(num_classes):
        cls_logits = alias_probs[:, alias_to_class == cls_idx]
        if mode == "max":
            class_probs.append(cls_logits.max(dim=1).values)
        elif mode == "mean":
            class_probs.append(cls_logits.mean(dim=1))
        else:
            raise ValueError(f"Unknown aggregation mode: {mode}")
    return torch.stack(class_probs, dim=1)


def predict_with_aliases(
    model: RADSegEncoder,
    image: torch.Tensor,
    orig_size: tuple[int, int],
    alias_to_class: torch.Tensor,
    num_classes: int,
    aggregation: str,
) -> np.ndarray:
    if model.slide_crop > 0:
        feat_map = model._sliding_inference(image, stride=model.slide_stride, crop_size=model.slide_crop)
    else:
        feat_map = model._single_inference(image)
    feat_map = model._self_correlating_global_aggregation(feat_map)
    alias_probs = model._get_seg_logits(feat_map)
    alias_probs = F.interpolate(alias_probs, size=orig_size, mode="bilinear", align_corners=False)
    b, _, h, w = alias_probs.shape
    flat = alias_probs.permute(0, 2, 3, 1).reshape(-1, alias_probs.shape[1])
    class_probs = aggregate_alias_logits(flat, alias_to_class, num_classes, aggregation)
    pred = class_probs.reshape(b, h, w, num_classes).argmax(dim=-1)
    return pred.squeeze(0).cpu().numpy().astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radseg_alias_prompt_probe.json"))
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--slide-crop", type=int, default=336)
    parser.add_argument("--slide-stride", type=int, default=224)
    parser.add_argument("--preprocess-mode", choices=("mmseg_rgb", "mmseg_bgr", "radio_external"), default="radio_external")
    parser.add_argument("--prompt-denoising-thresh", type=float, default=0.0)
    parser.add_argument("--aggregation", choices=("max", "mean"), default="max")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", "/home/user/data/downloads/torch")
    os.environ.setdefault("RADIO_REPO", "/home/user/method/RADIO-upstream")
    os.environ.setdefault("SIGLIP2_SO400M_MODEL_DIR", "/home/user/data/downloads/siglip2-so400m-patch16-naflex")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    labels = load_labels()
    alias_prompts: list[str] = []
    alias_to_class_list: list[int] = []
    alias_counts = {}
    for cls_idx, label in enumerate(labels):
        aliases = aliases_for_label(label)
        alias_counts[label] = len(aliases)
        alias_prompts.extend(aliases)
        alias_to_class_list.extend([cls_idx] * len(aliases))

    samples = select_samples(args.coco_root, args.stuff_root, args.max_images)
    mapping = source_to_train_id(labels)
    gts = [semantic_mask(args.stuff_root, sample, mapping) for sample in samples]

    model = RADSegEncoder(
        model_version="c-radio_v3-b",
        lang_model="siglip2",
        predict=True,
        classes=alias_prompts,
        sam_refinement=False,
        slide_crop=args.slide_crop,
        slide_stride=args.slide_stride,
        prompt_denoising_thresh=args.prompt_denoising_thresh,
        prediction_thresh=0.0,
        amp=args.amp,
    )
    radio_preprocessor = model.model.make_preprocessor_external()
    alias_to_class = torch.tensor(alias_to_class_list, dtype=torch.long, device=model.device)

    preds: list[np.ndarray] = []
    for sample in tqdm(samples, desc="alias prompts"):
        with Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB") as img:
            x = pil_to_rgb255(img, model.device)
        x = resize_shorter_side(x, args.shorter_side)
        x = preprocess_radseg_image(x, args.preprocess_mode, radio_preprocessor)
        with torch.inference_mode():
            preds.append(predict_with_aliases(model, x, (sample.height, sample.width), alias_to_class, len(labels), args.aggregation))

    results = {
        "max_images": len(samples),
        "shorter_side": args.shorter_side,
        "preprocess_mode": args.preprocess_mode,
        "aggregation": args.aggregation,
        "num_classes": len(labels),
        "num_alias_prompts": len(alias_prompts),
        "max_aliases_per_class": max(alias_counts.values()),
        "miou": compute_miou(preds, gts, len(labels)),
        "top_predicted": class_distribution(preds, labels),
        "top_ground_truth": class_distribution(gts, labels),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
