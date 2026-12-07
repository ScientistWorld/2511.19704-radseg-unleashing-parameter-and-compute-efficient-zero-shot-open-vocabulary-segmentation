"""Probe whether SigLIP2's final text projection is needed for RADSeg scoring.

The paper compares RADIO patch tokens passed through the SigLIP2 CLS adaptor
against SigLIP2 text embeddings. Current Transformers exposes a final text
projection whose output dimension differs from the RADIO adaptor output. This
diagnostic tests the preserved projection head by applying it symmetrically to
both image and text hidden features, without changing the default method path.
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

from data.coco_stuff_semseg import IGNORE_LABEL, CocoStuffSample, load_labels, select_samples, semantic_mask
from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side
from radseg.radseg import RADSegEncoder, compute_cos_sim


def class_iou(predictions: list[np.ndarray], samples: list[CocoStuffSample], stuff_root: Path, labels: list[str]) -> float:
    intersections = np.zeros(len(labels), dtype=np.float64)
    unions = np.zeros(len(labels), dtype=np.float64)
    for pred, sample in zip(predictions, samples):
        gt = semantic_mask(stuff_root, sample)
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
    return float(ious[valid_classes].mean()) if valid_classes.any() else 0.0


def normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--preprocess-mode", default="mmseg_rgb", choices=("mmseg_rgb", "mmseg_bgr", "radio_external"))
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radseg_projection_head_probe.json"))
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
        use_text_projection_head=False,
        amp=True,
    )
    radio_preprocessor = model.model.make_preprocessor_external()
    projection_head = getattr(model.lang_adaptor, "radio_text_projection_head", None)

    hidden_text = normalize(model.text_embeds.float())
    projected_text = None
    if projection_head is not None:
        projection_head = projection_head.to(model.device)
        projected_text = normalize(projection_head(hidden_text.to(model.device)).float())

    predictions: dict[str, list[np.ndarray]] = {"hidden_1152": [], "projected_1536": []}
    top_classes: dict[str, dict[str, int]] = {"hidden_1152": {}, "projected_1536": {}}
    dim_report: dict[str, int | None] = {
        "text_hidden_dim": int(hidden_text.shape[-1]),
        "projection_out_dim": int(projected_text.shape[-1]) if projected_text is not None else None,
    }

    with torch.inference_mode():
        for sample in tqdm(samples, desc="RADSeg projection-head probe"):
            img = Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB")
            x = pil_to_rgb255(img, model.device)
            x = resize_shorter_side(x, args.shorter_side)
            x = preprocess_radseg_image(x, args.preprocess_mode, radio_preprocessor)
            feat_map = model._sliding_inference(x, stride=model.slide_stride, crop_size=model.slide_crop)
            feat_map = model._self_correlating_global_aggregation(feat_map)
            aligned = model.align_spatial_features_with_language(feat_map, onehot=False)
            aligned = aligned.permute(0, 2, 3, 1).reshape(-1, aligned.shape[1]).float()
            dim_report["image_hidden_dim"] = int(aligned.shape[-1])

            logits = compute_cos_sim(hidden_text, aligned, softmax=True)
            pred = logits.argmax(dim=1).reshape(1, feat_map.shape[-2], feat_map.shape[-1]).float()
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(0), size=(sample.height, sample.width), mode="nearest"
            ).squeeze().cpu().numpy().astype(np.uint8)
            predictions["hidden_1152"].append(pred)

            if projected_text is not None:
                projected_image = normalize(projection_head(aligned.to(model.device)).float())
                logits = compute_cos_sim(projected_text, projected_image, softmax=True)
                pred = logits.argmax(dim=1).reshape(1, feat_map.shape[-2], feat_map.shape[-1]).float()
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(0), size=(sample.height, sample.width), mode="nearest"
                ).squeeze().cpu().numpy().astype(np.uint8)
                predictions["projected_1536"].append(pred)

    results = {"dimensions": dim_report, "variants": {}}
    for name, preds in predictions.items():
        if not preds:
            continue
        counts = np.bincount(np.concatenate([p.reshape(-1) for p in preds]), minlength=len(labels))
        top = counts.argsort()[::-1][:10]
        top_classes[name] = {labels[int(idx)]: int(counts[int(idx)]) for idx in top if counts[int(idx)]}
        results["variants"][name] = {
            "miou": class_iou(preds, samples, args.stuff_root, labels),
            "top_predicted_classes": top_classes[name],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
