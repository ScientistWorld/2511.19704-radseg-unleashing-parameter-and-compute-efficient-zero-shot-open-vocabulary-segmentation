"""Probe RADSeg/RADIO adaptor compatibility on a tiny COCO-Stuff slice.

This is a diagnostic script, not the benchmark evaluator. It runs the released
RADSeg computation while varying only where the RADIO SigLIP adaptor projection
is applied, then reports tiny-slice mIoU and prediction distributions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method/RADSeg-upstream")

from data.coco_stuff_semseg import IGNORE_LABEL, semantic_mask, select_samples, source_to_train_id, load_labels
from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side
from radseg.radseg import RADSegEncoder


def summarize_predictions(preds: list[np.ndarray], gts: list[np.ndarray], labels: list[str], top_k: int = 8) -> dict:
    pred_counts = np.zeros(len(labels), dtype=np.int64)
    gt_counts = np.zeros(len(labels), dtype=np.int64)
    intersections = np.zeros(len(labels), dtype=np.float64)
    unions = np.zeros(len(labels), dtype=np.float64)
    for pred, gt in zip(preds, gts):
        valid = gt != IGNORE_LABEL
        pred_valid = pred[valid]
        gt_valid = gt[valid]
        pred_counts += np.bincount(pred_valid, minlength=len(labels))[: len(labels)]
        gt_counts += np.bincount(gt_valid, minlength=len(labels))[: len(labels)]
        for cls_idx in range(len(labels)):
            pred_c = (pred == cls_idx) & valid
            gt_c = gt == cls_idx
            union = (pred_c | gt_c).sum()
            if union:
                intersections[cls_idx] += (pred_c & gt_c).sum()
                unions[cls_idx] += union

    valid_classes = unions > 0
    ious = np.divide(intersections, unions, out=np.zeros(len(labels)), where=valid_classes)

    def top(counts: np.ndarray) -> list[dict]:
        order = np.argsort(counts)[::-1][:top_k]
        return [{"class": labels[int(i)], "pixels": int(counts[int(i)])} for i in order if counts[int(i)] > 0]

    return {
        "miou": float(ious[valid_classes].mean() * 100.0) if valid_classes.any() else 0.0,
        "valid_classes": int(valid_classes.sum()),
        "top_predicted": top(pred_counts),
        "top_ground_truth": top(gt_counts),
    }


def adaptor_metadata(model: RADSegEncoder) -> dict:
    info: dict[str, object] = {
        "radio_patch_size": int(model.model.patch_size),
        "radio_embed_dim": int(model.model.model.embed_dim),
        "text_embedding_shape": list(model.text_embeds.shape),
        "text_embedding_dtype": str(model.text_embeds.dtype),
        "text_head_class": type(getattr(model.lang_adaptor.text_model, "head", None)).__name__,
    }
    dummy = torch.zeros(1, 4, model.model.model.embed_dim, device=model.device, dtype=torch.float32)
    with torch.inference_mode():
        for name in ("head_mlp", "feat_mlp"):
            module = getattr(model.lang_adaptor, name, None)
            if module is None:
                info[f"{name}_error"] = "missing"
                continue
            try:
                out = module(dummy)
                info[f"{name}_output_shape"] = list(out.shape)
                info[f"{name}_output_dtype"] = str(out.dtype)
            except Exception as exc:  # noqa: BLE001 - diagnostic output should preserve the failure.
                info[f"{name}_error"] = repr(exc)
    return info


def install_projection(model: RADSegEncoder, projection: str) -> None:
    """Switch dense language projection for diagnostics without editing RADSeg."""

    def align_with(module_name: str):
        def _align(self: RADSegEncoder, features: torch.FloatTensor, onehot: bool = True):
            if self.lang_adaptor is None:
                raise ValueError("Cannot align to language without a lang model")
            if not self.return_radio_features or (self.predict and onehot):
                return features
            batch, channels, height, width = features.shape
            flat = features.permute(0, 2, 3, 1).reshape(batch, -1, channels)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                out = getattr(self.lang_adaptor, module_name)(flat)
            return out.permute(0, 2, 1).reshape(batch, -1, height, width)

        return _align

    if projection == "head_after_scga":
        model.return_radio_features = True
        model.align_spatial_features_with_language = types.MethodType(align_with("head_mlp"), model)
    elif projection == "feat_after_scga":
        model.return_radio_features = True
        model.align_spatial_features_with_language = types.MethodType(align_with("feat_mlp"), model)
    elif projection == "head_before_scga":
        model.return_radio_features = False
    else:
        raise ValueError(f"Unknown projection mode: {projection}")


def run_projection(
    model: RADSegEncoder,
    projection: str,
    samples,
    labels: list[str],
    coco_root: Path,
    stuff_root: Path,
    shorter_side: int,
    preprocess_mode: str,
    radio_preprocessor,
) -> dict:
    install_projection(model, projection)
    mapping = source_to_train_id(labels)
    preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []
    for sample in tqdm(samples, desc=f"probe {projection}"):
        image_path = coco_root / "val2017" / sample.file_name
        with Image.open(image_path).convert("RGB") as img:
            x = pil_to_rgb255(img, model.device)
        x = resize_shorter_side(x, shorter_side)
        x = preprocess_radseg_image(x, preprocess_mode, radio_preprocessor)
        with torch.inference_mode():
            _, pred = model.encode_image_to_feat_map(
                x, orig_img_size=(sample.height, sample.width), return_preds=True, ignore_label=False
            )
        preds.append(pred.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8))
        gts.append(semantic_mask(stuff_root, sample, mapping))
    return summarize_predictions(preds, gts, labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radseg_compat_probe.json"))
    parser.add_argument("--max-images", type=int, default=8)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--slide-crop", type=int, default=336)
    parser.add_argument("--slide-stride", type=int, default=224)
    parser.add_argument("--prompt-denoising-thresh", type=float, default=0.0)
    parser.add_argument(
        "--preprocess-mode",
        choices=("mmseg_rgb", "mmseg_bgr", "radio_external"),
        default="mmseg_rgb",
    )
    parser.add_argument("--amp", action="store_true")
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
        slide_crop=args.slide_crop,
        slide_stride=args.slide_stride,
        prompt_denoising_thresh=args.prompt_denoising_thresh,
        prediction_thresh=0.0,
        amp=args.amp,
    )

    results = {
        "max_images": len(samples),
        "shorter_side": args.shorter_side,
        "preprocess_mode": args.preprocess_mode,
        "metadata": adaptor_metadata(model),
        "projections": {},
    }
    radio_preprocessor = model.model.make_preprocessor_external()
    for projection in ("head_after_scga", "feat_after_scga", "head_before_scga"):
        try:
            results["projections"][projection] = run_projection(
                model,
                projection,
                samples,
                labels,
                args.coco_root,
                args.stuff_root,
                args.shorter_side,
                args.preprocess_mode,
                radio_preprocessor,
            )
        except Exception as exc:  # noqa: BLE001 - keep all diagnostic failures in one artifact.
            results["projections"][projection] = {"error": repr(exc)}
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
