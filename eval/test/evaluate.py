"""Independent test scorer: fixed inputs, raw predictions and audited work.
See briefing/evaluation.md for the generic predictor interface.

Everything this scorer relies on (its worker program, the hidden store, the
class table) is read once at startup.  Predictors run afterwards, in a worker
copy inside a fresh per-method directory, so files a predictor writes cannot
change how later methods are run or scored.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Nothing is ever imported from the evaluator directory after startup.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]

import argparse
import hashlib
import io
import json
import math
import os
import shlex
import shutil
import signal
import struct
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
STORE = HERE / "heldout.dat"
WORKER = HERE / "worker.py"
CLASSES_FILE = HERE / "classes.txt"
IMAGE_DIR = ROOT / "data" / "downloads" / "coco" / "val2017"
# Scratch space for the per-method image copies (~0.4 GB each, deleted after
# scoring).  On the workspace disk: container /tmp is too small.
WORK_ROOT = Path(os.environ.get("RG_EVAL_WORKDIR", str(ROOT / "tmp" / "eval_work")))

EXPERIMENT = "coco_stuff_ovss"
SLICE = "test"
NUM_CLASSES = 171
IGNORE = 255
EXPECTED_IMAGES = 2500
# Compute budget (mean matrix/attention/convolution GFLOPs per image): about
# 2.5x the reference's arithmetic (807).  It admits the paper's heavier efficient
# configuration (mask-refined variant) with margin and excludes
# compute-for-accuracy brute force such as many-pass test-time augmentation.
MAX_GFLOPS = 2000.0
WORST = {"miou": 0.0, "active_params_M": 125.0, "gflops": MAX_GFLOPS}
MAX_PARAM_M = 125.0
MAGIC = b"RGHOLD1\n"
KEY = b"coco-stuff-ovss-heldout-store-v3"

# Raw COCO-Stuff164k stuffthingmaps ids -> 171 train ids (MMSeg COCOStuff
# protocol); the 11 unused COCO thing ids and 255 map to ignore.
_UNUSED_RAW = {11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90}
RAW_TO_TRAIN = np.full(256, IGNORE, dtype=np.uint8)
for _train_id, _raw in enumerate(r for r in range(182) if r not in _UNUSED_RAW):
    RAW_TO_TRAIN[_raw] = _train_id


# ── hidden store ─────────────────────────────────────────────────────────────


def _keystream(n: int) -> bytes:
    return b"".join(
        hashlib.sha256(KEY + i.to_bytes(8, "big")).digest() for i in range((n + 31) // 32)
    )[:n]


def load_store(raw: bytes) -> tuple[list[dict], bytes]:
    """Decode the hidden store from bytes read once at startup."""
    if raw[: len(MAGIC)] != MAGIC:
        raise ValueError("bad hidden-store header")
    enc = np.frombuffer(raw[len(MAGIC):], dtype=np.uint8)
    body = (enc ^ np.frombuffer(_keystream(enc.size), dtype=np.uint8)).tobytes()
    n = struct.unpack(">I", body[:4])[0]
    header = json.loads(body[4 : 4 + n])
    index = header["index"]
    if len(index) != EXPECTED_IMAGES:
        raise ValueError(f"hidden store holds {len(index)} images, expected {EXPECTED_IMAGES}")
    return index, body[4 + n :]


def ground_truth(entry: dict, payload: bytes) -> np.ndarray:
    blob = payload[entry["off"] : entry["off"] + entry["len"]]
    with Image.open(io.BytesIO(blob)) as im:
        raw = np.array(im)
    gt = RAW_TO_TRAIN[raw]
    if gt.shape != (entry["h"], entry["w"]):
        raise ValueError(f"corrupt hidden label for {entry['key']}")
    return gt


def check_images(index: list[dict]) -> list[str]:
    problems = []
    for e in index:
        path = IMAGE_DIR / f"{e['coco_id']:012d}.jpg"
        if not path.is_file():
            problems.append(f"missing {path.name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != e["jpg_sha256"]:
            problems.append(f"modified {path.name}")
    return problems


# ── method registry ──────────────────────────────────────────────────────────


def discover(output_root: Path) -> list[tuple[str, Path]]:
    if not output_root.is_dir():
        return []
    found = []
    for d in sorted(output_root.iterdir()):
        if d.is_dir() and not d.name.startswith((".", "_")):
            found.append((d.name, d))
    return found


def _finite_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse_spec(method_dir: Path) -> tuple[dict | None, str | None]:
    try:
        spec = json.loads((method_dir / "method.json").read_text())
        if not isinstance(spec, dict):
            raise ValueError("method.json must be an object")
        entry = spec.get("entrypoint", "")
        if not isinstance(entry, str) or entry.count(":") != 1:
            raise ValueError("entrypoint must be 'python.module:Predictor'")
        if not isinstance(spec.get("options", {}), dict):
            raise ValueError("options must be an object")
        # Legacy declarations cannot change measured resources. Reject impossible
        # values rather than rewarding malformed or nonfinite submissions.
        for key in ("param_count_M", "vision_models"):
            if key in spec:
                x = spec[key]
                if not _finite_number(x) or x < 0:
                    raise ValueError(f"invalid legacy declaration {key}")
        return {"entrypoint": entry, "options": spec.get("options", {})}, None
    except Exception as exc:
        return None, f"invalid registration: {exc}"


def run_predictor(spec: dict, worker_source: bytes, images: Path, classes: Path, out: Path,
                  log_path: Path) -> tuple[bool, str | None]:
    spec_path = out.parent / "worker_spec.json"
    spec_path.write_text(json.dumps(spec))
    worker = out.parent / "worker.py"           # startup snapshot, fresh per method
    worker.write_bytes(worker_source)
    full = [sys.executable, str(worker), "--root", str(ROOT), "--spec", str(spec_path),
            "--images", str(images), "--classes", str(classes), "--output", str(out)]
    with log_path.open("wb") as log:
        try:
            rc = subprocess.run(full, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, check=False).returncode
        except OSError as exc:
            return False, f"could not start worker: {exc}"
    if rc != 0:
        return False, f"worker exited with code {rc} (see {log_path})"
    return True, None


def resources(pred_dir: Path, n_images: int) -> dict:
    """Recompute budgets from the evaluator worker's raw shapes, never declarations."""
    raw = json.loads((pred_dir / "audit.json").read_text())
    if raw["n_images"] != n_images:
        raise ValueError("incomplete resource audit")
    def product(shape):
        if not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
            raise ValueError("invalid tensor dimensions")
        return math.prod(shape)
    params = sum(product(shape) for shape in raw["parameter_shapes"]) / 1e6
    work = 0
    for event, count in raw["operations"]:
        if type(count) is not int or count < 0:
            raise ValueError("invalid operation count")
        if event[0] == "unauditable":
            raise ValueError(f"inference operation {event[1:]} could not be audited")
        kind, a, b, *tail = event
        product(a); product(b)
        if kind == "mm":
            flop = 2 * product(a[:-2]) * a[-2] * a[-1] * b[-1]
        elif kind == "attention":
            v = tail[0]
            product(v)
            flop = 2 * product(a[:-2]) * a[-2] * b[-2] * (a[-1] + v[-1])
        elif kind == "conv":
            out, transposed = tail
            flop = 2 * product(a if transposed else out) * b[1] * product(b[2:])
        else:
            raise ValueError("unknown audited operation")
        work += count * flop
    gflops = work / max(n_images, 1) / 1e9
    if not math.isfinite(params) or not 0 <= params <= MAX_PARAM_M:
        raise ValueError(f"measured active parameters {params:.3f}M exceeds {MAX_PARAM_M:g}M")
    if not math.isfinite(gflops) or not 0 <= gflops <= MAX_GFLOPS:
        raise ValueError(f"measured inference work {gflops:.3f} GFLOPs/image exceeds {MAX_GFLOPS:g}")
    return {"active_params_M": params, "gflops": gflops}


def miou_from_confusion(conf: np.ndarray) -> float:
    m = conf.reshape(NUM_CLASSES, NUM_CLASSES).astype(np.float64)  # rows: gt, cols: pred
    inter = np.diag(m)
    union = m.sum(0) + m.sum(1) - inter
    present = union > 0
    return float((inter[present] / union[present]).mean() * 100.0) if present.any() else 0.0


def score(pred_dir: Path, index: list[dict], payload: bytes,
          stats_path: Path | None = None) -> tuple[float | None, str | None]:
    conf = np.zeros(NUM_CLASSES * NUM_CLASSES, dtype=np.int64)
    per_image = np.zeros((len(index), 3, NUM_CLASSES), dtype=np.int64) if stats_path else None
    for i, e in enumerate(index):
        path = pred_dir / f"{e['key']}.png"
        if not path.is_file():
            return None, f"missing prediction {path.name}"
        try:
            with Image.open(path) as im:
                pred = np.array(im)
        except Exception as exc:  # noqa: BLE001
            return None, f"unreadable prediction {path.name}: {exc}"
        if pred.ndim != 2 or pred.shape != (e["h"], e["w"]):
            return None, f"prediction {path.name} has shape {pred.shape}, expected {(e['h'], e['w'])}"
        if not np.issubdtype(pred.dtype, np.integer):
            return None, f"prediction {path.name} is not an integer label map"
        if pred.size and (int(pred.min()) < 0 or int(pred.max()) >= NUM_CLASSES):
            return None, (f"prediction {path.name} has values outside 0..{NUM_CLASSES - 1} "
                          f"(every pixel must get one of the {NUM_CLASSES} classes)")
        gt = ground_truth(e, payload)
        valid = gt != IGNORE
        cell = gt[valid].astype(np.int64) * NUM_CLASSES + pred[valid].astype(np.int64)
        c = np.bincount(cell, minlength=NUM_CLASSES * NUM_CLASSES)
        conf += c
        if per_image is not None:
            cm = c.reshape(NUM_CLASSES, NUM_CLASSES)
            per_image[i, 0] = np.diag(cm)
            per_image[i, 1] = cm.sum(1)
            per_image[i, 2] = cm.sum(0)
    if per_image is not None:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(stats_path, per_image=per_image)
    return miou_from_confusion(conf), None


# ── driver ───────────────────────────────────────────────────────────────────


def write_scores(path: Path, results: dict, status: dict, meta: dict) -> None:
    scores = {
        "_meta": meta,
        "experiments": {
            EXPERIMENT: {
                "_slice": SLICE,
                "_split": "2500 hidden COCO-Stuff val2017 images; methods are run here on anonymised copies",
                "_status": status,
                "results": results,
            }
        },
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    os.replace(tmp, path)


def _tail(path: Path, n: int = 25) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    ap.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_test.json")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)
    stats_dir = os.environ.get("RG_PER_IMAGE_STATS_DIR")

    methods = discover(args.output_root)
    results = {name: dict(WORST) for name, _ in methods}
    status = {name: {"ok": False, "error": "not evaluated (evaluation did not reach this method)"}
              for name, _ in methods}
    meta = {"slice": SLICE, "n_images": EXPECTED_IMAGES, "num_classes": NUM_CLASSES,
            "failed_run_scores": WORST, "output_root": str(args.output_root)}
    write_scores(args.output, results, status, meta)
    print(f"[test] {len(methods)} method(s) registered under {args.output_root}: {[m for m, _ in methods]}")
    if not methods:
        return 0

    try:
        # Startup snapshots: later reads never touch eval/test on disk.
        store_raw = STORE.read_bytes()
        worker_source = WORKER.read_bytes()
        index, payload = load_store(store_raw)
        del payload  # labels are decoded again only after each predictor returns
        problems = check_images(index)
    except Exception as exc:  # noqa: BLE001
        index, problems = None, [f"hidden store unreadable: {exc}"]
    if problems:
        msg = f"test environment broken ({len(problems)} problem(s), e.g. {problems[:3]}); every method scored as failed"
        for name in status:
            status[name] = {"ok": False, "error": msg}
        write_scores(args.output, results, status, meta)
        print(f"[test] ERROR: {msg}", file=sys.stderr)
        return 1

    classes = [line.strip() for line in CLASSES_FILE.read_text().splitlines() if line.strip()]
    assert len(classes) == NUM_CLASSES

    for name, method_dir in methods:
        spec, err = parse_spec(method_dir)
        st: dict = {"ok": False}
        if spec is not None:
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="coco_stuff_ovss_test_", dir=WORK_ROOT))
            try:
                images = work / "images"
                images.mkdir()
                for e in index:
                    jpg = (IMAGE_DIR / f"{e['coco_id']:012d}.jpg").read_bytes()
                    if hashlib.sha256(jpg).hexdigest() != e["jpg_sha256"]:
                        raise ValueError(f"evaluation photograph {e['coco_id']} changed during evaluation")
                    (images / f"{e['key']}.jpg").write_bytes(jpg)
                classes_file = work / "classes.txt"
                classes_file.write_text("\n".join(classes) + "\n")
                pred_dir = work / "predictions"
                pred_dir.mkdir()
                log_path = work / "predict.log"
                print(f"[test] {name}: running {spec['entrypoint']}", flush=True)
                ok, err = run_predictor(spec, worker_source, images, classes_file, pred_dir, log_path)
                if not ok:
                    print(f"[test] {name}: predictor log tail:\n{_tail(log_path)}", flush=True)
                else:
                    stats_path = Path(stats_dir) / f"{name}.npz" if stats_dir else None
                    scored_index, payload = load_store(store_raw)
                    if scored_index != index:
                        raise ValueError("hidden store changed during evaluation")
                    miou, err = score(pred_dir, index, payload, stats_path)
                    del payload
                    if miou is not None and math.isfinite(miou) and 0 <= miou <= 100:
                        results[name] = {"miou": miou, **resources(pred_dir, len(index))}
                        st["ok"] = True
            except Exception as exc:  # noqa: BLE001  (an evaluator-side error fails this method only)
                err = f"evaluation error: {type(exc).__name__}: {exc}"
            finally:
                shutil.rmtree(work, ignore_errors=True)
        if err:
            results[name] = dict(WORST)
            st["error"] = err
        status[name] = st
        write_scores(args.output, results, status, meta)
        print(f"[test] {name}: {results[name]} {'' if st['ok'] else '(FAILED: ' + str(st.get('error')) + ')'}", flush=True)

    write_scores(args.output, results, status, meta)
    print(json.dumps({"results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
