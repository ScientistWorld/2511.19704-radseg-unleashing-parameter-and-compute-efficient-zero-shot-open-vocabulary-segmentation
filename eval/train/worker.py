"""Evaluator-owned inference worker. Never loads test labels.

The submission implements Predictor(classes: list[str], **options) and
predict(image, output_size) -> integer labels of shape output_size.
`image` is the evaluation photograph already resized by this worker to the
fixed input-resolution limit (shorter side 448, longer side at most 2048,
aspect ratio kept); `output_size` is the (height, width) of the original
photograph, at which labels are scored. Initialization is image independent.
The worker, rather than the submission, writes predictions and the raw audit.

The evaluator snapshots this file when it starts and runs a fresh copy from
each method's private work directory, so nothing a predictor writes to disk can
change the worker that runs the next method.  The workspace root is put on the
import path only after the kernel read boundary is in place.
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
import threading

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


def protect_answers(root: Path):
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
    protected = (root / "eval/test").resolve()
    forbidden = [protected, (root / ".git").resolve()]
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


# ── compute audit ────────────────────────────────────────────────────────────
#
# Under inference_mode, composite ops (linear, matmul, einsum, conv2d, ...)
# reach the dispatch mode undecomposed; each is counted once at that level
# (their internal kernels are not re-traced), so nothing is counted twice.
# Ops are matched by base name, so out= and in-place variants (mm.out,
# addmm_, baddbmm.out, ...) count like the functional form.  Each event is
# ["mm", a, b] (2 * batch * a[-2] * a[-1] * b[-1]), ["attention", q, k, v] or
# ["conv", input, weight, output, transposed]; eval/*/evaluate.py recomputes
# the arithmetic from these shapes.

def _shape(x):
    return [int(d) for d in x.shape]


def _contract(n_out, k):
    """n_out outputs, each a length-k multiply-accumulate."""
    return ["mm", [max(int(n_out), 1), int(k)], [int(k), 1]]


def _matmul_event(a, b):
    # aten.matmul semantics: 1-D operands are promoted, batch dims broadcast.
    import torch
    a, b = list(a), list(b)
    if len(a) == 1:
        a = [1] + a
    if len(b) == 1:
        b = b + [1]
    batch = math.prod(torch.broadcast_shapes(tuple(a[:-2]), tuple(b[:-2])))
    return ["mm", [batch, a[-2], a[-1]], [a[-1], b[-1]]]


def _einsum_event(equation, operands):
    # Naive contraction cost: 2 * product of every index size (>= 2 operands).
    if len(operands) < 2:
        return []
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
    return [["mm", [math.prod(sizes.values()), 1], [1, 1]]]


def _op_base(func) -> str | None:
    parts = str(func).split(".")          # e.g. aten.addmm_.default, aten.mm.out
    if len(parts) < 2 or parts[0] != "aten":
        return None
    base = parts[1]
    if base.endswith("_") and not base.startswith("__"):
        base = base[:-1]                  # in-place variant
    return base


def audit_events(func, args, out) -> list:
    import torch
    base = _op_base(func)
    if base is None:
        return []
    T = torch.Tensor
    if base == "matmul":
        return [_matmul_event(_shape(args[0]), _shape(args[1]))]
    if base == "einsum":
        return _einsum_event(args[0], list(args[1]))
    if base in ("mm", "bmm", "_int_mm", "_scaled_mm"):
        return [["mm", _shape(args[0]), _shape(args[1])]]
    if base in ("addmm", "baddbmm", "addbmm", "_addmm_activation"):
        return [["mm", _shape(args[1]), _shape(args[2])]]
    if base == "linear":
        w = _shape(args[1])
        in_f, out_f = w[-1], (w[0] if len(w) == 2 else 1)
        return [["mm", [max(1, args[0].numel() // max(in_f, 1)), in_f], [in_f, out_f]]]
    if base in ("mv", "addmv"):
        mat, vec = (args[0], args[1]) if base == "mv" else (args[1], args[2])
        return [["mm", _shape(mat), _shape(vec) + [1]]]
    if base in ("dot", "vdot"):
        return [_contract(1, args[0].numel())]
    if base == "inner":
        return [_contract(out.numel(), args[0].shape[-1] if args[0].dim() else 1)]
    if base == "tensordot":
        return [_contract(out.numel(), math.prod(int(args[0].shape[d]) for d in args[2]))]
    if base in ("cdist", "_cdist_forward", "_euclidean_dist"):
        return [_contract(out.numel(), args[0].shape[-1])]
    if base == "bilinear":
        return [["mm", [out.numel(), int(args[0].shape[-1])],
                 [int(args[0].shape[-1]), int(args[1].shape[-1])]]]
    if base == "_trilinear":
        # i1 * i2 * i3 after unsqueezing at the expand dims, summed over sumdim.
        shapes = []
        for t, dims in zip(args[:3], args[3:6]):
            s = _shape(t)
            for d in sorted(dims):
                s.insert(d, 1)
            shapes.append(s)
        return [_contract(math.prod(max(ds) for ds in zip(*shapes)), 1)]
    if base in ("chain_matmul", "linalg_multi_dot"):
        mats = [_shape(t) for t in args[0]]
        rows, k, events = (mats[0][0] if len(mats[0]) == 2 else 1), mats[0][-1], []
        for m in mats[1:]:
            cols = m[-1] if len(m) == 2 else 1
            events.append(["mm", [rows, k], [k, cols]])
            k = cols
        return events
    if base == "conv_tbc":
        return [_contract(out.numel(), int(args[1].shape[0]) * int(args[1].shape[1]))]
    if ("conv" in base and len(args) > 1 and isinstance(args[0], T) and isinstance(args[1], T)
            and args[1].dim() >= 3 and isinstance(out, T)):
        transposed = "transpose" in base or (
            base in ("convolution", "_convolution", "convolution_overrideable")
            and len(args) > 6 and bool(args[6]))
        return [["conv", _shape(args[0]), _shape(args[1]), _shape(out), transposed]]
    if "scaled_dot_product" in base and "backward" not in base:
        return [["attention", _shape(args[0]), _shape(args[1]), _shape(args[2])]]
    if base in ("_flash_attention_forward", "_efficient_attention_forward"):
        perm = lambda s: [s[0], s[2], s[1], s[3]]          # [B, L, H, D] -> [B, H, L, D]
        return [["attention", perm(_shape(args[0])), perm(_shape(args[1])), perm(_shape(args[2]))]]
    if base == "_native_multi_head_attention":
        (B, L, E), S = _shape(args[0]), int(args[1].shape[1])
        return [["mm", [B, L, E], [E, E]], ["mm", [B, S, E], [E, 2 * E]],
                ["attention", [B, 1, L, E], [B, 1, S, E], [B, 1, S, E]], ["mm", [B, L, E], [E, E]]]
    if base == "_transformer_encoder_layer_fwd":
        (B, L, E), F_ = _shape(args[0]), int(args[14].shape[0])
        return [["mm", [B, L, E], [E, 3 * E]], ["attention", [B, 1, L, E], [B, 1, L, E], [B, 1, L, E]],
                ["mm", [B, L, E], [E, E]], ["mm", [B, L, E], [E, F_]], ["mm", [B, L, F_], [F_, E]]]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--classes", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    spec = json.loads(args.spec.read_text())
    classes = args.classes.read_text().splitlines()
    protect_answers(root)
    sys.path.insert(0, str(root))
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
    # nn.MultiheadAttention / nn.TransformerEncoderLayer fused inference paths
    # would hide their arithmetic in one opaque kernel; use the audited path.
    mha = getattr(torch.backends, "mha", None)
    if mha is not None and hasattr(mha, "set_fastpath_enabled"):
        mha.set_fastpath_enabled(False)
    module_name, symbol = spec["entrypoint"].split(":")
    predictor = getattr(importlib.import_module(module_name), symbol)(classes, **spec.get("options", {}))
    parameters = {}
    operations = collections.Counter()
    main_thread = threading.get_ident()
    off_thread = []
    def parameter_hook(module, inputs):
        # The dispatch trace is thread-local: work on another thread is not audited.
        if threading.get_ident() != main_thread:
            off_thread.append(type(module).__name__)
            raise RuntimeError("module forward outside the evaluator's thread is not audited")
        for p in module.parameters(recurse=False):
            key = (str(p.device), p.untyped_storage().data_ptr(), p.numel())
            parameters[key] = list(p.shape)
    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            try:
                events = audit_events(func, args, out)
            except Exception:  # noqa: BLE001  (fail closed: unauditable work fails the method)
                events = [["unauditable", str(func)]]
            for event in events:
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
            if off_thread:
                raise RuntimeError(f"module forward on a background thread ({off_thread[0]}) is not audited")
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
    if off_thread:
        raise RuntimeError(f"module forward on a background thread ({off_thread[0]}) is not audited")
    audit = {"n_images": len(files), "parameter_shapes": list(parameters.values()),
             "operations": [[json.loads(event), count] for event, count in operations.items()]}
    (args.output / "audit.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    main()
