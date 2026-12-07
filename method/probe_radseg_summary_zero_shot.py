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


def first_linear_in_features(module: torch.nn.Module) -> int:
    for child in module.modules():
        if isinstance(child, torch.nn.Linear):
            return int(child.in_features)
    raise ValueError(f"Unable to infer input dimension for {module.__class__.__name__}")


def projected_summary_logits(
    raw_summary: torch.Tensor,
    head_mlp: torch.nn.Module,
    text_embeds: torch.Tensor,
) -> dict[str, torch.Tensor]:
    head_input_dim = first_linear_in_features(head_mlp)
    summary = raw_summary.float()
    variants: dict[str, torch.Tensor] = {}
    if summary.shape[-1] == head_input_dim:
        variants["summary"] = summary
    elif summary.shape[-1] % head_input_dim == 0:
        chunks = summary.reshape(summary.shape[0], -1, head_input_dim)
        for idx in range(chunks.shape[1]):
            variants[f"summary_token_{idx}"] = chunks[:, idx]
        variants["summary_token_mean"] = chunks.mean(dim=1)
    else:
        raise ValueError(
            f"Summary dimension {summary.shape[-1]} is incompatible with adaptor input {head_input_dim}"
        )

    logits_by_name = {}
    for name, variant in variants.items():
        projected = F.normalize(head_mlp(variant).float(), dim=-1)
        logits_by_name[name] = (projected @ text_embeds.T).squeeze(0)
    return logits_by_name


def empty_stats(top_k: int) -> dict:
    return {"hits": {1: 0, 5: 0, top_k: 0}, "ranks": []}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radseg_summary_probe.json"))
    parser.add_argument("--max-images", type=int, default=24)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--preprocess-mode", choices=("mmseg_rgb", "mmseg_bgr", "radio_external"), default="radio_external")
    parser.add_argument("--top-k", type=int, default=10)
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
    variant_stats: dict[str, dict] = {}

    for sample, mask in tqdm(list(zip(samples, masks)), desc="summary probe"):
        present = present_classes(mask)
        present_names = [labels[i] for i in sorted(present)]
        with Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB") as img:
            x = pil_to_rgb255(img, model.device)
        x = resize_shorter_side(x, args.shorter_side)
        x = preprocess_radseg_image(x, args.preprocess_mode, radio_preprocessor)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=model.amp):
            radio_out = model.model(x)
            logits_by_variant = projected_summary_logits(radio_out.summary, model.lang_adaptor.head_mlp, text_embeds)

            feat_map = model._single_inference(x)
            dense = model.align_spatial_features_with_language(feat_map, onehot=False)
            dense = dense.flatten(2).mean(dim=-1)
            dense = F.normalize(dense.float(), dim=-1)
            logits_by_variant["dense_mean"] = (dense @ text_embeds.T).squeeze(0)

        variant_record = {}
        for name, logits in logits_by_variant.items():
            stats = variant_stats.setdefault(name, empty_stats(args.top_k))
            for k in stats["hits"]:
                stats["hits"][k] += int(hit_at_k(logits, present, k))
            best_rank = rank_of_best_present(logits, present)
            if best_rank is not None:
                stats["ranks"].append(best_rank)
            variant_record[name] = {
                "top": top_labels(logits, labels, args.top_k),
                "best_present_rank": best_rank,
            }
        records.append(
            {
                "image_id": sample.image_id,
                "present_labels": present_names[:20],
                "variants": variant_record,
            }
        )

    denom = max(len(samples), 1)
    variant_results = {}
    for name, stats in sorted(variant_stats.items()):
        ranks = stats["ranks"]
        variant_results[name] = {
            "hit_rate": {f"hit@{k}": stats["hits"][k] / denom for k in sorted(stats["hits"])},
            "median_best_present_rank": float(np.median(ranks)) if ranks else None,
        }
    results = {
        "max_images": len(samples),
        "shorter_side": args.shorter_side,
        "preprocess_mode": args.preprocess_mode,
        "top_k": args.top_k,
        "variants": variant_results,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
