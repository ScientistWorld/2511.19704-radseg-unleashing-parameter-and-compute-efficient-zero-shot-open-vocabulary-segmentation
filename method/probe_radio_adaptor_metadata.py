#!/usr/bin/env python3
"""Inspect RADIO checkpoint teacher/adaptor metadata without running inference."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "mean": float(value.float().mean()) if value.numel() and value.numel() < 1000000 else None,
        }
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return repr(value)


def _shape_summary(state_dict: dict[str, Any]) -> dict[str, Any]:
    prefix_counter: Counter[str] = Counter()
    teacher_shapes: dict[str, dict[str, list[int]]] = defaultdict(dict)

    teacher_key_re = re.compile(r"^_(heads|feature_projections)\.([^.]+)\.(.+)$")
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        prefix_counter[key.split(".", 1)[0]] += 1
        match = teacher_key_re.match(key)
        if match:
            block, teacher, suffix = match.groups()
            if suffix.endswith("weight") or suffix.endswith("bias"):
                teacher_shapes[teacher][f"{block}.{suffix}"] = list(value.shape)

    return {
        "top_level_prefix_counts": dict(prefix_counter.most_common()),
        "teacher_projection_shapes": {
            teacher: dict(sorted(shapes.items()))
            for teacher, shapes in sorted(teacher_shapes.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/downloads/torch/hub/checkpoints/c-radio_v3-b_half.pth.tar"),
    )
    parser.add_argument("--output", type=Path, default=Path("notes/reproduction_probes/radio_adaptor_metadata.json"))
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict_ema") or checkpoint["state_dict"]
    raw_args = checkpoint.get("args")
    ckpt_args = vars(raw_args) if hasattr(raw_args, "__dict__") else raw_args

    teachers = []
    if isinstance(ckpt_args, dict):
        teachers = ckpt_args.get("teachers", [])

    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_keys": sorted(checkpoint.keys()),
        "uses_state_dict_ema": "state_dict_ema" in checkpoint,
        "args_summary": {
            key: _jsonable(value)
            for key, value in (ckpt_args or {}).items()
            if key
            in {
                "teachers",
                "cls_token_per_teacher",
                "dtype",
                "model",
                "patch_size",
                "spectral_reparam",
                "spectral_heads",
                "damp",
            }
        },
        "teacher_names": [teacher.get("name") for teacher in teachers if isinstance(teacher, dict)],
        "teacher_types": {
            teacher.get("name"): teacher.get("type")
            for teacher in teachers
            if isinstance(teacher, dict)
        },
        "shape_summary": _shape_summary(state_dict),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
