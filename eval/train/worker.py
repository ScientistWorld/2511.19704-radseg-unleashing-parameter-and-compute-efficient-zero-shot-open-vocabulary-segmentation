"""Evaluator-owned inference worker. Never loads test labels.

The submission implements Predictor(classes: list[str], **options) and
predict(image, output_size) -> integer labels of shape output_size.
`image` is the evaluation photograph already resized by this worker to the
fixed input-resolution limit (shorter side 448, longer side at most 2048,
aspect ratio kept); `output_size` is the (height, width) of the original
photograph, at which labels are scored. Initialization is image independent.
The worker, rather than the submission, writes predictions and the raw audit.
"""
from __future__ import annotations
import argparse
import collections
import ctypes
import importlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Input-resolution limit of the benchmark protocol for COCO-Stuff ("mid"
# setting): MMCV-style rescale to fit (2048, 448) with the aspect ratio kept,
# +0.5 rounding, OpenCV bilinear interpolation on the uint8 RGB photograph.
# No method sees the evaluation photograph at a higher resolution.
MAX_LONG_SIDE = 2048
MAX_SHORT_SIDE = 448


def limit_resolution(rgb):
    import cv2
    import numpy as np
    arr = np.asarray(rgb)
    h, w = arr.shape[:2]
    factor = min(MAX_LONG_SIDE / max(h, w), MAX_SHORT_SIDE / min(h, w))
    size = (int(w * factor + 0.5), int(h * factor + 0.5))
    return cv2.resize(arr, size, interpolation=cv2.INTER_LINEAR)


def protect_answers():
    """Landlock denies file reads beneath eval/test, including symlink aliases.

    This is a kernel access boundary, not obfuscation. Fail closed if unavailable.
    Both development and test workers use the same restriction.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    def check(result):
        if result < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return result
    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]
    class Beneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int)]
    READ_FILE, READ_DIR = 4, 8
    check(libc.syscall(444, 0, 0, 1))
    attr = Ruleset(READ_FILE | READ_DIR)
    ruleset = check(libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0))
    protected = (ROOT / "eval/test").resolve()
    forbidden = [protected, (ROOT / ".git").resolve()]
    def allow(path, access):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = Beneath(access, fd)
            check(libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0))
        finally:
            os.close(fd)
    allow(Path("/"), READ_DIR)
    def grant(node):
        for path in node.iterdir():
            try:
                target = path.resolve()
                if any(target == p or p in target.parents for p in forbidden):
                    continue
                if any(target in p.parents for p in forbidden):
                    if not path.is_symlink():
                        grant(path)
                    continue
                allow(path, READ_FILE | READ_DIR if path.is_dir() else READ_FILE)
            except (FileNotFoundError, PermissionError):
                pass
    grant(Path("/"))
    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    check(libc.syscall(446, ruleset, 0))
    os.close(ruleset)
    try:
        (protected / "heldout.dat").read_bytes()
    except PermissionError:
        return
    raise RuntimeError("test answer boundary failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--classes", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    classes = args.classes.read_text().splitlines()
    protect_answers()
    import numpy as np
    from PIL import Image
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    random_seed = 0
    import random
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module_name, symbol = spec["entrypoint"].split(":")
    predictor = getattr(importlib.import_module(module_name), symbol)(classes, **spec.get("options", {}))
    parameters = {}
    operations = collections.Counter()
    def parameter_hook(module, inputs):
        for p in module.parameters(recurse=False):
            key = (str(p.device), p.untyped_storage().data_ptr(), p.numel())
            parameters[key] = list(p.shape)
    def matmul_event(a, b):
        # aten.matmul semantics: 1-D operands are promoted, batch dims broadcast.
        a, b = list(a), list(b)
        if len(a) == 1:
            a = [1] + a
        if len(b) == 1:
            b = b + [1]
        batch = math.prod(torch.broadcast_shapes(tuple(a[:-2]), tuple(b[:-2])))
        return ["mm", [batch, a[-2], a[-1]], [a[-1], b[-1]]]
    def einsum_event(equation, operands):
        # Naive contraction cost: 2 * product of every index size (>= 2 operands).
        if len(operands) < 2:
            return None
        terms = equation.replace(" ", "").split("->")[0].split(",")
        sizes = {}
        for term, t in zip(terms, operands):
            dims = list(t.shape)
            if "..." in term:
                pre, post = term.split("...")
                n_ell = len(dims) - len(pre) - len(post)
                labels = list(pre) + [f"_{n_ell - 1 - i}" for i in range(n_ell)] + list(post)
            else:
                labels = list(term)
            for label, d in zip(labels, dims):
                sizes[label] = max(sizes.get(label, 1), int(d))
        return ["mm", [math.prod(sizes.values()), 1], [1, 1]]
    # Under inference_mode, composite ops (linear, matmul, einsum, conv2d, ...)
    # reach this mode undecomposed; each is counted once at that level (their
    # internal kernels are not re-traced), so nothing is counted twice.
    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            op = str(func)
            event = None
            shape = lambda x: list(x.shape)
            if op == "aten.matmul.default":
                event = matmul_event(shape(args[0]), shape(args[1]))
            elif op == "aten.einsum.default":
                event = einsum_event(args[0], list(args[1]))
            elif op.startswith(("aten.conv1d.", "aten.conv2d.", "aten.conv3d.")):
                event = ["conv", shape(args[0]), shape(args[1]), shape(out), False]
            elif op.startswith(("aten.conv_transpose1d.", "aten.conv_transpose2d.", "aten.conv_transpose3d.")):
                event = ["conv", shape(args[0]), shape(args[1]), shape(out), True]
            elif op == "aten._convolution.default":
                event = ["conv", shape(args[0]), shape(args[1]), shape(out), bool(args[6])]
            elif op in ("aten.mm.default", "aten.bmm.default"):
                event = ["mm", shape(args[0]), shape(args[1])]
            elif op in ("aten.addmm.default", "aten.baddbmm.default", "aten.addbmm.default",
                        "aten._addmm_activation.default"):
                event = ["mm", shape(args[1]), shape(args[2])]
            elif op == "aten.linear.default":
                out_f, in_f = shape(args[1])
                event = ["mm", [max(1, args[0].numel() // max(in_f, 1)), in_f], [in_f, out_f]]
            elif op in ("aten.mv.default", "aten.addmv.default"):
                mat, vec = (args[0], args[1]) if op == "aten.mv.default" else (args[1], args[2])
                event = ["mm", shape(mat), shape(vec) + [1]]
            elif op in ("aten.dot.default", "aten.vdot.default"):
                event = ["mm", [1] + shape(args[0]), shape(args[1]) + [1]]
            elif op == "aten.convolution.default":
                event = ["conv", shape(args[0]), shape(args[1]), shape(out), bool(args[6])]
            elif "scaled_dot_product" in op and "backward" not in op:
                event = ["attention", shape(args[0]), shape(args[1]), shape(args[2])]
            if event:
                operations[json.dumps(event, separators=(",", ":"))] += 1
            return out
    hook = torch.nn.modules.module.register_module_forward_pre_hook(parameter_hook)
    files = sorted(args.images.glob("*.jpg"))
    try:
        for i, path in enumerate(files):
            with Image.open(path) as im:
                full = im.convert("RGB")
            output_size = (full.height, full.width)
            image = Image.fromarray(limit_resolution(full))
            del full
            with torch.inference_mode(), Trace():
                pred = predictor.predict(image, output_size)
            if isinstance(pred, torch.Tensor):
                pred = pred.detach().cpu().numpy()
            pred = np.asarray(pred)
            if not np.issubdtype(pred.dtype, np.integer) or pred.ndim != 2:
                raise ValueError("predict must return a 2D integer label map")
            if tuple(pred.shape) != output_size:
                raise ValueError(f"predict returned shape {tuple(pred.shape)}, expected output_size {output_size}")
            if pred.size and (pred.min() < 0 or pred.max() >= len(classes)):
                raise ValueError("prediction outside fixed vocabulary")
            Image.fromarray(pred.astype(np.uint8)).save(args.output / (path.stem + ".png"))
            if i % 250 == 0:
                print(f"worker: {i}/{len(files)}", flush=True)
    finally:
        hook.remove()
    audit = {"n_images": len(files), "parameter_shapes": list(parameters.values()),
             "operations": [[json.loads(event), count] for event, count in operations.items()]}
    (args.output / "audit.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    main()
