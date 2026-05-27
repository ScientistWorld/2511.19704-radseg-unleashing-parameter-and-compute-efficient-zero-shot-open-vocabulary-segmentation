"""Run RADSeg on the COCO-Stuff 164k validation benchmark slice."""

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
from torchvision import transforms as T
from tqdm import tqdm

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/method/RADSeg-upstream")

from data.coco_stuff_semseg import load_labels, select_samples
from radseg.radseg import RADSegEncoder


def jsonable_settings(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def resize_shorter_side(img: torch.Tensor, shorter_side: int) -> torch.Tensor:
    _, _, h, w = img.shape
    scale = shorter_side / min(h, w)
    new_h = max(16, (int(round(h * scale)) // 16) * 16)
    new_w = max(16, (int(round(w * scale)) // 16) * 16)
    return F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)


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
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("TORCH_HOME", "/home/user/data/downloads/torch")
    os.environ.setdefault("RADIO_REPO", "/home/user/method/RADIO-upstream")
    os.environ.setdefault("SIGLIP2_MODEL_DIR", "/home/user/data/downloads/siglip2-giant-opt-patch16-384")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.output_dir / "predictions"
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
    preprocessor = model.model.make_preprocessor_external()

    tfm = T.ToTensor()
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
            x = tfm(img).unsqueeze(0).to(model.device)
            x = resize_shorter_side(x, args.shorter_side)
            x = preprocessor(x)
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
