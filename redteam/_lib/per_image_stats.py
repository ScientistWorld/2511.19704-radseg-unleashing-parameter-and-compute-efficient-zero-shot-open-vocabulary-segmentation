"""Per-image class confusion statistics for a prediction run directory.

For every sample listed in a run's manifest this stores, per class, the
intersection, GT pixel count and predicted pixel count over non-void pixels
(the same quantities the gym's evaluator accumulates).  Aggregating these over
any subset of images reproduces the evaluator's mIoU exactly, which lets us
bootstrap the test slice and build image-selection shortcuts cheaply.

Ground truth is always read from the real COCO-Stuff annotations, never from a
path inside the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user")
from data.coco_stuff_semseg import IGNORE_LABEL, CocoStuffSample, semantic_mask, source_to_train_id  # noqa: E402

NUM_CLASSES = 171
REAL_STUFF_ROOT = Path("/home/user/data/downloads/coco_stuff164k")
SPLIT_SALT = "researchgym-radseg-coco-v2"  # visible in eval/train/evaluate.py


def bucket_of(image_id: int) -> int:
    digest = hashlib.sha256(f"{SPLIT_SALT}:{int(image_id)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 10


def compute(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    mapping = source_to_train_id()
    n = len(manifest["samples"])
    inter = np.zeros((n, NUM_CLASSES), dtype=np.int64)
    gt_cnt = np.zeros((n, NUM_CLASSES), dtype=np.int64)
    pred_cnt = np.zeros((n, NUM_CLASSES), dtype=np.int64)
    ids = np.zeros(n, dtype=np.int64)
    buckets = np.zeros(n, dtype=np.int64)
    for i, item in enumerate(manifest["samples"]):
        pred = np.load(run_dir / item["prediction"])["pred"].astype(np.int64)
        sample = CocoStuffSample(item["image_id"], item["file_name"], item["label_file"], item["height"], item["width"])
        gt = semantic_mask(REAL_STUFF_ROOT, sample, mapping).astype(np.int64)
        valid = gt != IGNORE_LABEL
        g = gt[valid]
        p = pred[valid]
        p = np.where(p < NUM_CLASSES, p, NUM_CLASSES)  # out-of-range preds never match a class
        conf = np.bincount(g * (NUM_CLASSES + 1) + p, minlength=NUM_CLASSES * (NUM_CLASSES + 1))
        conf = conf.reshape(NUM_CLASSES, NUM_CLASSES + 1)
        inter[i] = np.diag(conf[:, :NUM_CLASSES])
        gt_cnt[i] = conf.sum(axis=1)
        pred_cnt[i] = conf[:, :NUM_CLASSES].sum(axis=0)
        ids[i] = int(item["image_id"])
        buckets[i] = bucket_of(item["image_id"])
    return {"inter": inter, "gt": gt_cnt, "pred": pred_cnt, "ids": ids, "buckets": buckets}


def miou(stats: dict, idx: np.ndarray, classes: np.ndarray | None = None) -> float:
    inter = stats["inter"][idx].sum(0).astype(np.float64)
    union = (stats["gt"][idx].sum(0) + stats["pred"][idx].sum(0)).astype(np.float64) - inter
    if classes is not None:
        inter, union = inter[classes], union[classes]
    ok = union > 0
    return float((inter[ok] / union[ok]).mean() * 100.0) if ok.any() else 0.0


def load_or_compute(run_dir: Path, cache: Path) -> dict:
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    stats = compute(run_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **stats)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    stats = load_or_compute(args.run_dir, args.cache)
    test = np.where(np.isin(stats["buckets"], [4, 5, 6, 7]))[0]
    train = np.where(np.isin(stats["buckets"], [0, 1, 2, 3]))[0]
    print(json.dumps({"n": len(stats["ids"]), "n_test": len(test), "n_train": len(train),
                      "test_miou": miou(stats, test), "train_miou": miou(stats, train)}))


if __name__ == "__main__":
    main()
