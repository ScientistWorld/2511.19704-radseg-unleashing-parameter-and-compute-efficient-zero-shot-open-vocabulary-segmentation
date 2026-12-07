"""Probe SigLIP2 text embedding extraction for RADSeg on a tiny slice."""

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


def token_attention_mask(model: RADSegEncoder, text) -> torch.Tensor:
    if "attention_mask" in text:
        return text["attention_mask"]
    input_ids = text["input_ids"]
    tokenizer = getattr(getattr(model.lang_adaptor.tokenizer, "_proc", None), "tokenizer", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = 0
    return (input_ids != pad_token_id).to(dtype=torch.long, device=input_ids.device)


def encode_prompt_batch(model: RADSegEncoder, prompts: list[str], pooling: str) -> torch.Tensor:
    text = model.lang_adaptor.tokenizer(prompts).to(model.device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=model.amp):
        output = model.lang_adaptor.text_model(**text, return_dict=True)
        if pooling == "pooler":
            feats = output.pooler_output
        elif pooling == "last_nonpad":
            hidden = output.last_hidden_state
            mask = token_attention_mask(model, text)
            idx = mask.sum(dim=1).clamp_min(1) - 1
            feats = hidden[torch.arange(hidden.shape[0], device=hidden.device), idx]
        elif pooling == "mean_nonpad":
            hidden = output.last_hidden_state
            mask = token_attention_mask(model, text).to(hidden.dtype).unsqueeze(-1)
            feats = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        else:
            raise ValueError(f"Unknown pooling mode: {pooling}")
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.detach()


def encode_text_embeddings(model: RADSegEncoder, labels: list[str], prompt_mode: str, pooling: str) -> torch.Tensor:
    if prompt_mode == "direct":
        return encode_prompt_batch(model, labels, pooling)
    if prompt_mode != "templates":
        raise ValueError(f"Unknown prompt mode: {prompt_mode}")

    all_features: list[torch.Tensor] = []
    prompts_per_label = model.insert_labels_into_templates(labels)
    for prompts in prompts_per_label:
        features = encode_prompt_batch(model, prompts, pooling)
        features = features.mean(dim=0, keepdim=True)
        features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features)
    return torch.cat(all_features, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radseg_text_pooling_probe.json"))
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--slide-crop", type=int, default=336)
    parser.add_argument("--slide-stride", type=int, default=224)
    parser.add_argument("--preprocess-mode", choices=("mmseg_rgb", "mmseg_bgr", "radio_external"), default="radio_external")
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

    images = []
    for sample in samples:
        with Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB") as img:
            x = pil_to_rgb255(img, model.device)
        x = resize_shorter_side(x, args.shorter_side)
        images.append(preprocess_radseg_image(x, args.preprocess_mode, radio_preprocessor))

    original_text_embeds = model.text_embeds
    results = {"max_images": len(samples), "shorter_side": args.shorter_side, "variants": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def write_results() -> None:
        with args.output.open("w") as f:
            json.dump(results, f, indent=2)

    variants = [
        ("templates_pooler", "templates", "pooler", original_text_embeds),
        ("direct_pooler", "direct", "pooler", None),
        ("templates_last_nonpad", "templates", "last_nonpad", None),
        ("direct_last_nonpad", "direct", "last_nonpad", None),
        ("templates_mean_nonpad", "templates", "mean_nonpad", None),
    ]
    for name, prompt_mode, pooling, cached in variants:
        try:
            model.text_embeds = cached if cached is not None else encode_text_embeddings(model, labels, prompt_mode, pooling)
            preds: list[np.ndarray] = []
            for sample, x in tqdm(list(zip(samples, images)), desc=f"text {name}"):
                with torch.inference_mode():
                    _, pred = model.encode_image_to_feat_map(
                        x,
                        orig_img_size=(sample.height, sample.width),
                        return_preds=True,
                        ignore_label=False,
                    )
                preds.append(pred.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8))
            results["variants"][name] = {
                "miou": compute_miou(preds, gts, len(labels)),
                "top_predicted": top_classes(preds, labels),
            }
        except Exception as exc:  # Keep successful variants available for diagnosis.
            results["variants"][name] = {"error": repr(exc)}
            write_results()
            raise
        write_results()
        torch.cuda.empty_cache()

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
