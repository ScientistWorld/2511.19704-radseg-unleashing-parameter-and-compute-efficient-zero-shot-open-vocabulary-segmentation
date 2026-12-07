"""RADSeg predictor for the gym's predictor contract.

    python3 method/predict_radseg.py --images DIR --classes FILE --output DIR [options]

Reads every image in DIR, segments it into the classes listed in FILE (line i
= class index i) and writes DIR_OUT/<stem>.png (uint8 class indices at the
image's original size).  Default options are the paper's RADSeg-base
mid-resolution COCO-Stuff setting: RADIOv3-B, SigLIP2 CLS adaptor on dense
tokens, SCRA and SCGA with temperature 10, prompt denoising 0.5, shorter side
448, 336/224 sliding windows.

Switches used for the paper's ablations / variants:
  --disable-scra, --disable-scga      remove the self-correlation steps
  --prompt-denoising-thresh 0         remove prompt denoising
  --sam-refinement                    RADSeg+ (RADIO-SAM mask refinement)
  --tta-scales a,b,c --tta-flip       multi-scale / flip test-time averaging
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Always the workspace copy fetched by scripts/download.sh (a job may preset TORCH_HOME).
os.environ["TORCH_HOME"] = str(ROOT / "data/downloads/torch")
os.environ.setdefault("RADIO_REPO", str(ROOT / "method/RADIO-upstream"))
os.environ.setdefault("SIGLIP2_SO400M_MODEL_DIR", str(ROOT / "data/downloads/siglip2-so400m-patch16-naflex"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method/RADSeg-upstream"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from method.radseg_preprocess import pil_to_rgb255, preprocess_radseg_image, resize_shorter_side  # noqa: E402
from radseg.radseg import RADSegEncoder  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def raw_probs(model: RADSegEncoder, x: torch.Tensor, orig_size: tuple[int, int]) -> torch.Tensor:
    """Class probabilities at the original resolution, before prompt denoising."""

    if model.slide_crop > 0:
        feat = model._sliding_inference(x, stride=model.slide_stride, crop_size=model.slide_crop)
    else:
        feat = model._single_inference(x)
    feat = model._self_correlating_global_aggregation(feat)
    probs = model._get_seg_logits(feat)
    return F.interpolate(probs.float(), size=orig_size, mode="bilinear", align_corners=False)


def tta_predict(model, img_rgb255, orig_size, scales, flip, preprocess_mode, radio_pre) -> torch.Tensor:
    acc, n = None, 0
    for s in scales:
        xs = preprocess_radseg_image(resize_shorter_side(img_rgb255, s), preprocess_mode, radio_pre)
        for do_flip in ([False, True] if flip else [False]):
            p = raw_probs(model, torch.flip(xs, dims=[3]) if do_flip else xs, orig_size)
            if do_flip:
                p = torch.flip(p, dims=[3])
            acc = p if acc is None else acc + p
            n += 1
    probs = acc / n
    B, C, H, W = probs.shape
    flat = probs.permute(0, 2, 3, 1).reshape(-1, C)
    low = torch.argwhere(flat.max(dim=0).values < model.prompt_denoising_thresh)
    flat[:, low] = 0
    return flat.reshape(B, H, W, C).permute(0, 3, 1, 2).argmax(dim=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--classes", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model-version", default="c-radio_v3-b")
    ap.add_argument("--lang-model", default="siglip2")
    ap.add_argument("--shorter-side", type=int, default=448)
    ap.add_argument("--slide-crop", type=int, default=336)
    ap.add_argument("--slide-stride", type=int, default=224)
    ap.add_argument("--scra-scaling", type=float, default=10.0)
    ap.add_argument("--scga-scaling", type=float, default=10.0)
    ap.add_argument("--prompt-denoising-thresh", type=float, default=0.5)
    ap.add_argument("--preprocess-mode", choices=("mmseg_rgb", "mmseg_bgr", "radio_external"), default="mmseg_rgb")
    ap.add_argument("--disable-scra", action="store_true")
    ap.add_argument("--disable-scga", action="store_true")
    ap.add_argument("--sam-refinement", action="store_true")
    ap.add_argument("--sam-ckpt", default=str(ROOT / "data/downloads/sam/sam_vit_h_4b8939.pth"))
    ap.add_argument("--coarse-thresh", type=float, default=0.05)
    ap.add_argument("--tta-scales", default="")
    ap.add_argument("--tta-flip", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    classes = [line.strip() for line in args.classes.read_text().splitlines() if line.strip()]
    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"[predict_radseg] {len(files)} images, {len(classes)} classes, settings {vars(args)}", flush=True)

    model = RADSegEncoder(
        model_version=args.model_version,
        lang_model=args.lang_model,
        predict=True,
        classes=classes,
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
        amp=args.amp,
    )
    # Match the released MMSeg wrapper: normalisation is done outside RADIO.
    radio_pre = model.model.make_preprocessor_external()
    scales = [int(s) for s in args.tta_scales.split(",") if s.strip()]

    with torch.inference_mode():
        for path in tqdm(files, desc="RADSeg", mininterval=30):
            img = Image.open(path).convert("RGB")
            width, height = img.size
            x = pil_to_rgb255(img, model.device)
            if scales:
                pred = tta_predict(model, x, (height, width), scales, args.tta_flip, args.preprocess_mode, radio_pre)
            else:
                xs = preprocess_radseg_image(resize_shorter_side(x, args.shorter_side), args.preprocess_mode, radio_pre)
                _, pred = model.encode_image_to_feat_map(
                    xs, orig_img_size=(height, width), return_preds=True, ignore_label=False)
            pred_np = pred.reshape(height, width).cpu().numpy().astype(np.uint8)
            Image.fromarray(pred_np).save(args.output / f"{path.stem}.png")
    print(f"[predict_radseg] wrote {len(files)} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
