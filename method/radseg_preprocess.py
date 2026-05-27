"""Image preprocessing variants for RADSeg experiments."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MMSEG_MEAN = torch.tensor([122.771, 116.746, 104.094], dtype=torch.float32).view(1, 3, 1, 1)
MMSEG_STD = torch.tensor([68.501, 66.632, 70.323], dtype=torch.float32).view(1, 3, 1, 1)


def pil_to_rgb255(img: Image.Image, device: str | torch.device) -> torch.Tensor:
    """Convert a PIL RGB image to BCHW float tensor in 0..255 RGB order."""

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return x


def resize_shorter_side(img: torch.Tensor, shorter_side: int) -> torch.Tensor:
    _, _, h, w = img.shape
    scale = shorter_side / min(h, w)
    new_h = max(16, (int(round(h * scale)) // 16) * 16)
    new_w = max(16, (int(round(w * scale)) // 16) * 16)
    return F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)


def preprocess_radseg_image(
    img_rgb255: torch.Tensor,
    mode: str,
    radio_preprocessor=None,
) -> torch.Tensor:
    """Match either RADIO's default conditioner or RADSeg's MMSeg wrapper.

    `radio_external` is the RADIO hub example path used in early smoke tests.
    The MMSeg modes disable RADIO's internal conditioner and feed already
    normalized 0..255 images, matching the released RADSeg evaluation wrapper.
    """

    if mode == "radio_external":
        if radio_preprocessor is None:
            raise ValueError("radio_external preprocessing requires the RADIO preprocessor")
        return radio_preprocessor(img_rgb255 / 255.0)

    if mode == "mmseg_rgb":
        x = img_rgb255
    elif mode == "mmseg_bgr":
        x = img_rgb255[:, [2, 1, 0], :, :]
    else:
        raise ValueError(f"Unknown preprocessing mode: {mode}")

    mean = MMSEG_MEAN.to(device=x.device, dtype=x.dtype)
    std = MMSEG_STD.to(device=x.device, dtype=x.dtype)
    return (x - mean) / std
