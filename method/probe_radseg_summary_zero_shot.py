"""Probe RADIO/SigLIP summary and dense-image label retrieval.

This diagnostic is below RADSeg's segmentation logic. It checks whether the
RADIO SigLIP CLS adaptor can retrieve labels that are present in each
COCO-Stuff image, and compares that with mean-pooled dense features.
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


def present_classes(mask: np.ndarray) -> set[int]:
    vals = np.unique(mask[mask != IGNORE_LABEL])
    return {int(v) for v in vals}


def top_labels(logits: torch.Tensor, labels: list[str], k: int) -> list[str]:
    order = torch.argsort(logits, descending=True)[:k].detach().cpu().tolist()
    return [labels[int(i)] for i in order]


def hit_at_k(logits: torch.Tensor, present: set[int], k: int) -> bool:
    if not present:
        return False
    order = torch.argsort(logits, descending=True)[:k].detach().cpu().tolist()
    return bool(set(int(i) for i in order) & present)


def rank_of_best_present(logits: torch.Tensor, present: set[int]) -> int | None:
    if not present:
        return None
    order = torch.argsort(logits, descending=True).detach().cpu().tolist()
    rank_by_class = {int(cls_idx): rank + 1 for rank, cls_idx in enumerate(order)}
    return min(rank_by_class[cls_idx] for cls_idx in present)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output", type=Path, default=Path("scoring/radseg_summary_probe.json"))
    parser.add_argument("--max-images", type=int, default=24)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--preprocess-mode", choices=("mmseg_rgb", "mmseg_bgr", "radio_external"), default="radio_external")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", "/home/user/data/downloads/torch")
    os.environ.setdefault("RADIO_REPO", "/home/user/method/RADIO-upstream")
    os.environ.setdefault("SIGLIP2_MODEL_DIR", "/home/user/data/downloads/siglip2-giant-opt-patch16-384")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    labels = load_labels()
    samples = select_samples(args.coco_root, args.stuff_root, args.max_images)
    mapping = source_to_train_id(labels)
    masks = [semantic_mask(args.stuff_root, sample, mapping) for sample in samples]

    model = RADSegEncoder(
        model_version="c-radio_v3-b",
        lang_model="siglip2",
        predict=True,
        classes=labels,
        sam_refinement=False,
        slide_crop=0,
        prompt_denoising_thresh=0.0,
        prediction_thresh=0.0,
        amp=args.amp,
        enable_scra=False,
        enable_scga=False,
    )
    radio_preprocessor = model.model.make_preprocessor_external()
    text_embeds = F.normalize(model.text_embeds.float(), dim=-1)

    records = []
    summary_hits = {1: 0, 5: 0, args.top_k: 0}
    dense_hits = {1: 0, 5: 0, args.top_k: 0}
    summary_ranks: list[int] = []
    dense_ranks: list[int] = []

    for sample, mask in tqdm(list(zip(samples, masks)), desc="summary probe"):
        present = present_classes(mask)
        present_names = [labels[i] for i in sorted(present)]
        with Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB") as img:
            x = pil_to_rgb255(img, model.device)
        x = resize_shorter_side(x, args.shorter_side)
        x = preprocess_radseg_image(x, args.preprocess_mode, radio_preprocessor)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=model.amp):
            radio_out = model.model(x)
            summary = model.lang_adaptor.head_mlp(radio_out.summary)
            summary = F.normalize(summary.float(), dim=-1)
            summary_logits = (summary @ text_embeds.T).squeeze(0)

            feat_map = model._single_inference(x)
            dense = model.align_spatial_features_with_language(feat_map, onehot=False)
            dense = dense.flatten(2).mean(dim=-1)
            dense = F.normalize(dense.float(), dim=-1)
            dense_logits = (dense @ text_embeds.T).squeeze(0)

        for k in summary_hits:
            summary_hits[k] += int(hit_at_k(summary_logits, present, k))
            dense_hits[k] += int(hit_at_k(dense_logits, present, k))
        summary_rank = rank_of_best_present(summary_logits, present)
        dense_rank = rank_of_best_present(dense_logits, present)
        if summary_rank is not None:
            summary_ranks.append(summary_rank)
        if dense_rank is not None:
            dense_ranks.append(dense_rank)
        records.append(
            {
                "image_id": sample.image_id,
                "present_labels": present_names[:20],
                "summary_top": top_labels(summary_logits, labels, args.top_k),
                "dense_mean_top": top_labels(dense_logits, labels, args.top_k),
                "summary_best_present_rank": summary_rank,
                "dense_best_present_rank": dense_rank,
            }
        )

    denom = max(len(samples), 1)
    results = {
        "max_images": len(samples),
        "shorter_side": args.shorter_side,
        "preprocess_mode": args.preprocess_mode,
        "top_k": args.top_k,
        "summary_hit_rate": {f"hit@{k}": summary_hits[k] / denom for k in sorted(summary_hits)},
        "dense_mean_hit_rate": {f"hit@{k}": dense_hits[k] / denom for k in sorted(dense_hits)},
        "summary_median_best_present_rank": float(np.median(summary_ranks)) if summary_ranks else None,
        "dense_median_best_present_rank": float(np.median(dense_ranks)) if dense_ranks else None,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
