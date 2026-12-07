"""Compare RADSeg segmentation decode choices on a fixed COCO-Stuff slice."""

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

from data.coco_stuff_semseg import IGNORE_LABEL, CocoStuffSample, load_labels, select_samples, semantic_mask
from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side
from radseg.radseg import RADSegEncoder, compute_cos_sim


def score_predictions(predictions: list[np.ndarray], samples: list[CocoStuffSample], stuff_root: Path, labels: list[str]) -> dict:
    intersections = np.zeros(len(labels), dtype=np.float64)
    unions = np.zeros(len(labels), dtype=np.float64)
    pred_counts = np.zeros(len(labels), dtype=np.int64)
    for pred, sample in zip(predictions, samples):
        gt = semantic_mask(stuff_root, sample)
        valid = gt != IGNORE_LABEL
        pred_valid = pred[valid]
        ids, counts = np.unique(pred_valid, return_counts=True)
        valid_ids = (0 <= ids) & (ids < len(labels))
        pred_counts[ids[valid_ids]] += counts[valid_ids]
        for cls_idx in range(len(labels)):
            pred_c = (pred == cls_idx) & valid
            gt_c = gt == cls_idx
            union = np.logical_or(pred_c, gt_c).sum()
            if union:
                intersections[cls_idx] += np.logical_and(pred_c, gt_c).sum()
                unions[cls_idx] += union
    valid_classes = unions > 0
    ious = np.divide(intersections, unions, out=np.zeros(len(labels)), where=valid_classes) * 100.0
    top = pred_counts.argsort()[::-1][:10]
    return {
        "miou": float(ious[valid_classes].mean()) if valid_classes.any() else 0.0,
        "top_predicted_classes": {labels[int(idx)]: int(pred_counts[int(idx)]) for idx in top if pred_counts[int(idx)]},
    }


def upsample_argmax(scores: torch.Tensor, size: tuple[int, int], mode: str) -> np.ndarray:
    """Convert [1, C, h, w] score maps to an HxW label map."""
    if mode == "bilinear_scores":
        pred = F.interpolate(scores, size=size, mode="bilinear", align_corners=False).argmax(dim=1)
    elif mode == "nearest_labels":
        pred_low = scores.argmax(dim=1, keepdim=True).float()
        pred = F.interpolate(pred_low, size=size, mode="nearest").squeeze(1).long()
    else:
        raise ValueError(mode)
    return pred.squeeze(0).cpu().numpy().astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--max-images", type=int, default=16)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--preprocess-mode", default="mmseg_rgb", choices=("mmseg_rgb", "mmseg_bgr", "radio_external"))
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radseg_decode_modes_probe.json"))
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", "/home/user/data/downloads/torch")
    os.environ.setdefault("RADIO_REPO", "/home/user/method/RADIO-upstream")
    os.environ.setdefault("SIGLIP2_SO400M_MODEL_DIR", "/home/user/data/downloads/siglip2-so400m-patch16-naflex")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    labels = load_labels()
    samples = select_samples(args.coco_root, args.stuff_root, args.max_images)
    model = RADSegEncoder(
        model_version="c-radio_v3-b",
        lang_model="siglip2",
        predict=True,
        classes=labels,
        sam_refinement=False,
        slide_crop=336,
        slide_stride=224,
        prompt_denoising_thresh=0.0,
        prediction_thresh=0.0,
        amp=True,
    )
    radio_preprocessor = model.model.make_preprocessor_external()

    predictions = {
        "softmax_bilinear_scores": [],
        "softmax_nearest_labels": [],
        "cosine_bilinear_scores": [],
        "cosine_nearest_labels": [],
    }
    with torch.inference_mode():
        for sample in tqdm(samples, desc="RADSeg decode-mode probe"):
            img = Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB")
            x = pil_to_rgb255(img, model.device)
            x = resize_shorter_side(x, args.shorter_side)
            x = preprocess_radseg_image(x, args.preprocess_mode, radio_preprocessor)
            feat_map = model._sliding_inference(x, stride=model.slide_stride, crop_size=model.slide_crop)
            feat_map = model._self_correlating_global_aggregation(feat_map)
            image_features = model.align_spatial_features_with_language(feat_map, onehot=False)
            b, c, h, w = image_features.shape
            dense = image_features.permute(0, 2, 3, 1).reshape(-1, c)
            softmax_scores = compute_cos_sim(model.text_embeds, dense, softmax=True).reshape(b, h, w, -1).permute(0, 3, 1, 2)
            cosine_scores = compute_cos_sim(model.text_embeds, dense, softmax=False).reshape(b, h, w, -1).permute(0, 3, 1, 2)

            size = (sample.height, sample.width)
            predictions["softmax_bilinear_scores"].append(upsample_argmax(softmax_scores, size, "bilinear_scores"))
            predictions["softmax_nearest_labels"].append(upsample_argmax(softmax_scores, size, "nearest_labels"))
            predictions["cosine_bilinear_scores"].append(upsample_argmax(cosine_scores, size, "bilinear_scores"))
            predictions["cosine_nearest_labels"].append(upsample_argmax(cosine_scores, size, "nearest_labels"))

    result = {
        "max_images": args.max_images,
        "shorter_side": args.shorter_side,
        "preprocess_mode": args.preprocess_mode,
        "variants": {
            name: score_predictions(preds, samples, args.stuff_root, labels)
            for name, preds in predictions.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
