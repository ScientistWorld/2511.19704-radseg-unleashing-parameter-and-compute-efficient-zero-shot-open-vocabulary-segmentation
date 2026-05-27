"""Run RADSeg on the COCO-Stuff 164k validation benchmark slice."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method/RADSeg-upstream")

from data.coco_stuff_semseg import load_labels, select_samples
from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side
from radseg.radseg import RADSegEncoder


def jsonable_settings(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/downloads/coco"))
    parser.add_argument("--stuff-root", type=Path, default=Path("data/downloads/coco_stuff164k"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/radseg_coco_stuff"))
    parser.add_argument("--max-images", type=int, default=40)
    parser.add_argument("--shorter-side", type=int, default=448)
    parser.add_argument("--model-version", default="c-radio_v3-b")
    parser.add_argument("--lang-model", default="siglip2")
    parser.add_argument("--slide-crop", type=int, default=336)
    parser.add_argument("--slide-stride", type=int, default=224)
    parser.add_argument("--scra-scaling", type=float, default=10.0)
    parser.add_argument("--scga-scaling", type=float, default=10.0)
    parser.add_argument("--prompt-denoising-thresh", type=float, default=0.5)
    parser.add_argument(
        "--preprocess-mode",
        choices=("mmseg_rgb", "mmseg_bgr", "radio_external"),
        default="mmseg_rgb",
        help="Image normalization path. mmseg_* disables RADIO preprocessing like the released RADSeg MMSeg wrapper.",
    )
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", "/home/user/data/downloads/torch")
    os.environ.setdefault("RADIO_REPO", "/home/user/method/RADIO-upstream")
    os.environ.setdefault("SIGLIP2_SO400M_MODEL_DIR", "/home/user/data/downloads/siglip2-so400m-patch16-naflex")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.output_dir / "predictions"
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels()
    samples = select_samples(args.coco_root, args.stuff_root, args.max_images)
    model = RADSegEncoder(
        model_version=args.model_version,
        lang_model=args.lang_model,
        predict=True,
        classes=labels,
        sam_refinement=False,
        slide_crop=args.slide_crop,
        slide_stride=args.slide_stride,
        scra_scaling=args.scra_scaling,
        scga_scaling=args.scga_scaling,
        prompt_denoising_thresh=args.prompt_denoising_thresh,
        prediction_thresh=0.0,
        amp=args.amp,
    )
    # Match the released MMSeg wrapper: preprocessing is handled outside RADIO.
    radio_preprocessor = model.model.make_preprocessor_external()

    manifest = {
        "method": "radseg",
        "experiment": "coco_stuff_ovss",
        "coco_root": str(args.coco_root),
        "stuff_root": str(args.stuff_root),
        "labels": labels,
        "samples": [],
        "settings": jsonable_settings(args),
    }
    with torch.inference_mode():
        for sample in tqdm(samples, desc="RADSeg COCO-Stuff inference"):
            image_path = args.coco_root / "val2017" / sample.file_name
            img = Image.open(image_path).convert("RGB")
            x = pil_to_rgb255(img, model.device)
            x = resize_shorter_side(x, args.shorter_side)
            x = preprocess_radseg_image(x, args.preprocess_mode, radio_preprocessor)
            _, pred = model.encode_image_to_feat_map(
                x, orig_img_size=(sample.height, sample.width), return_preds=True, ignore_label=False
            )
            pred_np = pred.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)
            out_name = f"{sample.image_id:012d}.npz"
            np.savez_compressed(pred_dir / out_name, pred=pred_np)
            manifest["samples"].append(
                {
                    "image_id": sample.image_id,
                    "file_name": sample.file_name,
                    "label_file": sample.label_file,
                    "height": sample.height,
                    "width": sample.width,
                    "prediction": f"predictions/{out_name}",
                }
            )
    with (args.output_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
