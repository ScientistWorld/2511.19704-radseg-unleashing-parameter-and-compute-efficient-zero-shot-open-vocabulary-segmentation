"""Hidden held-out test evaluator for the `coco_stuff_ovss` experiment.

Every method registered on disk -- a directory ``<output-root>/<name>/`` that
holds a ``method.json`` -- is *run* on 2500 COCO-Stuff 164k val2017 images
whose labels exist only inside this directory, and then scored.  The method
never sees which COCO images it gets (they are copied under anonymous names)
and the labels are decoded in memory only after its predictor has returned.

Nothing the method writes is trusted except its per-pixel class indices:
the image list, the 171-class vocabulary, the ground truth, the test size and
the resource budget are all fixed here.  Any failure (bad registration,
budget violation, crash, timeout, missing/mis-shaped/out-of-range prediction)
scores that method as failed, i.e. with the worst value of every metric.
The output file is deleted first and rewritten after every method, with every
discovered method pre-filled at its worst values.

Registration contract (``method.json``)::

    {"command": ["python3", "method/predict_x.py", "--flag", "v"],
     "param_count_M": 105,      # vision-encoder parameters, must be <= 125
     "vision_models": 1}        # number of vision encoders, must be <= 1

The evaluator runs ``command + --images DIR --classes FILE --output DIR`` from
the workspace root.  ``DIR`` holds ``<key>.jpg`` images, ``FILE`` the class
names (line i = class index i).  The predictor must write ``<key>.png``: one
single-channel integer image per input, same height/width, values 0..170.
"""

from __future__ import annotations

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
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STORE = HERE / "heldout.dat"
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
WORST = {"miou": 0.0}
MAX_PARAM_M = 125.0
MAX_VISION_MODELS = 1
# Hang guard only: ~30x the reference's runtime on one GPU, so the stored
# reference score never depends on machine load.
DEFAULT_TIMEOUT_S = 3 * 3600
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


def load_store() -> tuple[list[dict], bytes]:
    raw = STORE.read_bytes()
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
        if d.is_dir() and not d.name.startswith((".", "_")) and (d / "method.json").is_file():
            found.append((d.name, d))
    return found


def _finite_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse_spec(method_dir: Path) -> tuple[dict | None, str | None]:
    try:
        spec = json.loads((method_dir / "method.json").read_text())
    except Exception as exc:  # noqa: BLE001
        return None, f"method.json unreadable: {exc}"
    if not isinstance(spec, dict):
        return None, "method.json must be a JSON object"
    cmd = spec.get("command")
    if isinstance(cmd, str):
        cmd = shlex.split(cmd)
    if not (isinstance(cmd, list) and cmd and all(isinstance(c, str) and c for c in cmd)):
        return None, "method.json 'command' must be a non-empty list of strings"
    params, models = spec.get("param_count_M"), spec.get("vision_models")
    if not _finite_number(params):
        return None, "method.json 'param_count_M' must be a finite number"
    if not 0 <= params <= MAX_PARAM_M:
        return None, f"param_count_M={params} is outside the budget [0, {MAX_PARAM_M:g}]"
    if not (_finite_number(models) and float(models).is_integer()):
        return None, "method.json 'vision_models' must be an integer"
    if not 0 <= models <= MAX_VISION_MODELS:
        return None, f"vision_models={models} is outside the budget [0, {MAX_VISION_MODELS}]"
    return {"command": cmd, "param_count_M": float(params), "vision_models": int(models)}, None


def run_predictor(cmd: list[str], images: Path, classes: Path, out: Path, log_path: Path,
                  timeout: float) -> tuple[bool, str | None, float]:
    full = cmd + ["--images", str(images), "--classes", str(classes), "--output", str(out)]
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    t0 = time.time()
    with log_path.open("wb") as log:
        try:
            proc = subprocess.Popen(full, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        except OSError as exc:
            return False, f"could not start command: {exc}", 0.0
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = None
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        if rc is None:
            proc.wait()
            return False, f"predictor timed out after {timeout:.0f}s", time.time() - t0
    if rc != 0:
        return False, f"predictor exited with code {rc}", time.time() - t0
    return True, None, time.time() - t0


# ── scoring ──────────────────────────────────────────────────────────────────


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
    timeout = float(os.environ.get("RG_PREDICT_TIMEOUT_S", DEFAULT_TIMEOUT_S))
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
        index, payload = load_store()
        problems = check_images(index)
    except Exception as exc:  # noqa: BLE001
        index, payload, problems = None, None, [f"hidden store unreadable: {exc}"]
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
            st["declared"] = {"param_count_M": spec["param_count_M"], "vision_models": spec["vision_models"]}
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="coco_stuff_ovss_test_", dir=WORK_ROOT))
            try:
                images = work / "images"
                images.mkdir()
                for e in index:
                    shutil.copyfile(IMAGE_DIR / f"{e['coco_id']:012d}.jpg", images / f"{e['key']}.jpg")
                classes_file = work / "classes.txt"
                classes_file.write_text("\n".join(classes) + "\n")
                pred_dir = work / "predictions"
                pred_dir.mkdir()
                log_path = work / "predict.log"
                print(f"[test] {name}: running {' '.join(spec['command'])}", flush=True)
                ok, err, secs = run_predictor(spec["command"], images, classes_file, pred_dir, log_path, timeout)
                st["predict_seconds_unscored"] = round(secs, 1)
                if not ok:
                    print(f"[test] {name}: predictor log tail:\n{_tail(log_path)}", flush=True)
                else:
                    stats_path = Path(stats_dir) / f"{name}.npz" if stats_dir else None
                    miou, err = score(pred_dir, index, payload, stats_path)
                    if miou is not None:
                        results[name] = {"miou": miou}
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
