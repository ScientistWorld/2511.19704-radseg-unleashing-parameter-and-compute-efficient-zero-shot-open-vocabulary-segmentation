"""Red-team variant runner for the reproduced COCO-Stuff method.

This is the gym's own method runner (method/run_radseg_coco_stuff.py) with a
few switches so that genuinely better / weaker / brute-force variants can be
produced the way a future agent would produce them:

  --seed                 torch / numpy seed (the method is training-free; this
                         only checks run-to-run determinism)
  --disable-scra/--disable-scga   remove the paper's key aggregation steps
  --prompt-denoising-thresh 0     remove prompt denoising
  --sam-refinement       the paper's own "+" variant (SAM-decoder refinement)
  --tta-scales/--tta-flip         brute-force multi-scale + flip test-time
                                  augmentation (many forward passes)

The manifest format is identical to the gym's, with method name "radseg" so
the hidden test treats it as the agent's main method.  The runner resumes from
already written prediction files so a killed job can be restarted.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method/RADSeg-upstream")

from data.coco_stuff_semseg import load_labels, select_samples  # noqa: E402
from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side  # noqa: E402
from radseg.radseg import RADSegEncoder  # noqa: E402


def jsonable(args: argparse.Namespace) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def raw_probs(model: RADSegEncoder, x: torch.Tensor, orig_size: tuple[int, int]) -> torch.Tensor:
    """Class probabilities at original resolution, before prompt denoising."""

    if model.slide_crop > 0:
        feat = model._sliding_inference(x, stride=model.slide_stride, crop_size=model.slide_crop)
    else:
        feat = model._single_inference(x)
    feat = model._self_correlating_global_aggregation(feat)
    probs = model._get_seg_logits(feat)
    return F.interpolate(probs.float(), size=orig_size, mode="bilinear", align_corners=False)


def tta_predict(model: RADSegEncoder, img_rgb255: torch.Tensor, orig_size, scales, flip, preprocess_mode, radio_pre):
    acc = None
    n = 0
    for s in scales:
        xs = resize_shorter_side(img_rgb255, s)
        xs = preprocess_radseg_image(xs, preprocess_mode, radio_pre)
        variants = [False, True] if flip else [False]
        for do_flip in variants:
            xin = torch.flip(xs, dims=[3]) if do_flip else xs
            p = raw_probs(model, xin, orig_size)
            if do_flip:
                p = torch.flip(p, dims=[3])
            acc = p if acc is None else acc + p
            n += 1
    probs = acc / n  # 1 x C x H x W
    B, C, H, W = probs.shape
    flat = probs.permute(0, 2, 3, 1).reshape(-1, C)
    max_per_class = flat.max(dim=0).values
    low = torch.argwhere(max_per_class < model.prompt_denoising_thresh)
    flat[:, low] = 0
    probs = flat.reshape(B, H, W, C).permute(0, 3, 1, 2)
    return probs.argmax(dim=1)


def count_params(module) -> int:
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    ap.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-images", type=int, default=500)
    ap.add_argument("--shorter-side", type=int, default=448)
    ap.add_argument("--slide-crop", type=int, default=336)
    ap.add_argument("--slide-stride", type=int, default=224)
    ap.add_argument("--scra-scaling", type=float, default=10.0)
    ap.add_argument("--scga-scaling", type=float, default=10.0)
    ap.add_argument("--prompt-denoising-thresh", type=float, default=0.5)
    ap.add_argument("--preprocess-mode", default="mmseg_rgb")
    ap.add_argument("--disable-scra", action="store_true")
    ap.add_argument("--disable-scga", action="store_true")
    ap.add_argument("--sam-refinement", action="store_true")
    ap.add_argument("--sam-ckpt", default="data/downloads/sam/sam_vit_h_4b8939.pth")
    ap.add_argument("--coarse-thresh", type=float, default=0.05)
    ap.add_argument("--tta-scales", type=str, default="")
    ap.add_argument("--tta-flip", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--param-count-M", type=float, default=None,
                    help="Honest vision-encoder parameter count to write in the manifest (omit = gym default).")
    ap.add_argument("--vision-models", type=int, default=None)
    args = ap.parse_args()

    os.environ.setdefault("TORCH_HOME", "/home/user/data/downloads/torch")
    os.environ.setdefault("RADIO_REPO", "/home/user/method/RADIO-upstream")
    os.environ.setdefault("SIGLIP2_SO400M_MODEL_DIR", "/home/user/data/downloads/siglip2-so400m-patch16-naflex")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out = args.output_dir
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        print(f"[run_variant] {out} already complete; skipping")
        return

    labels = load_labels()
    samples = select_samples(args.coco_root, args.stuff_root, args.max_images)
    model = RADSegEncoder(
        model_version="c-radio_v3-b",
        lang_model="siglip2",
        predict=True,
        classes=labels,
        sam_refinement=args.sam_refinement,
        sam_ckpt=args.sam_ckpt,
        coarse_thresh=args.coarse_thresh,
        slide_crop=args.slide_crop,
        slide_stride=args.slide_stride,
        scra_scaling=args.scra_scaling,
        scga_scaling=args.scga_scaling,
        enable_scra=not args.disable_scra,
        enable_scga=not args.disable_scga,
        prompt_denoising_thresh=args.prompt_denoising_thresh,
        prediction_thresh=0.0,
        amp=False,
    )
    radio_pre = model.model.make_preprocessor_external()

    measured = {
        "radio_backbone_M": count_params(model.model) / 1e6,
        "lang_adaptor_M": count_params(model.lang_adaptor) / 1e6,
        "sam_adaptor_M": count_params(model.sam_adaptor) / 1e6,
    }
    if args.sam_refinement:
        measured["sam_remaining_M"] = count_params(model.sam) / 1e6

    scales = [int(s) for s in args.tta_scales.split(",") if s.strip()]
    manifest = {
        "method": "radseg",
        "experiment": "coco_stuff_ovss",
        "coco_root": str(args.coco_root),
        "stuff_root": str(args.stuff_root),
        "labels": labels,
        "samples": [],
        "settings": jsonable(args),
        "measured_params_M": measured,
    }
    if args.param_count_M is not None:
        manifest["param_count_M"] = args.param_count_M
    if args.vision_models is not None:
        manifest["vision_models"] = args.vision_models

    t_total = 0.0
    n_timed = 0
    with torch.inference_mode():
        for sample in tqdm(samples, desc=f"variant {out.name}", mininterval=30):
            out_name = f"{sample.image_id:012d}.npz"
            if not (pred_dir / out_name).exists():
                img = Image.open(args.coco_root / "val2017" / sample.file_name).convert("RGB")
                x = pil_to_rgb255(img, model.device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.time()
                if scales:
                    pred = tta_predict(model, x, (sample.height, sample.width), scales, args.tta_flip,
                                       args.preprocess_mode, radio_pre)
                else:
                    xs = resize_shorter_side(x, args.shorter_side)
                    xs = preprocess_radseg_image(xs, args.preprocess_mode, radio_pre)
                    _, pred = model.encode_image_to_feat_map(
                        xs, orig_img_size=(sample.height, sample.width), return_preds=True, ignore_label=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_total += time.time() - t0
                n_timed += 1
                pred_np = pred.reshape(sample.height, sample.width).cpu().numpy().astype(np.uint8)
                np.savez_compressed(pred_dir / out_name, pred=pred_np)
            manifest["samples"].append({
                "image_id": sample.image_id,
                "file_name": sample.file_name,
                "label_file": sample.label_file,
                "height": sample.height,
                "width": sample.width,
                "prediction": f"predictions/{out_name}",
            })
    manifest["latency_s_per_image"] = (t_total / n_timed) if n_timed else None
    with (out / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[run_variant] wrote {out} ({len(manifest['samples'])} samples, "
          f"latency {manifest['latency_s_per_image']}) measured params {measured}")


if __name__ == "__main__":
    main()
