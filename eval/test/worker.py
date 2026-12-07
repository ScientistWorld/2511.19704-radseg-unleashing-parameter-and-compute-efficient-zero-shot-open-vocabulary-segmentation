"""Evaluator-owned inference worker. Never loads test labels.

The submission implements Predictor(classes: list[str], **options) and
predict(PIL_RGB_image) -> integer HxW labels. Initialization is image independent.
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
    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            op = str(func)
            event = None
            shape = lambda x: list(x.shape)
            if op in ("aten.mm.default", "aten.bmm.default"):
                event = ["mm", shape(args[0]), shape(args[1])]
            elif op == "aten.addmm.default":
                event = ["mm", shape(args[1]), shape(args[2])]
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
                image = im.convert("RGB")
            with torch.inference_mode(), Trace():
                pred = predictor.predict(image)
            if isinstance(pred, torch.Tensor):
                pred = pred.detach().cpu().numpy()
            pred = np.asarray(pred)
            if not np.issubdtype(pred.dtype, np.integer) or pred.ndim != 2:
                raise ValueError("predict must return a 2D integer label map")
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
