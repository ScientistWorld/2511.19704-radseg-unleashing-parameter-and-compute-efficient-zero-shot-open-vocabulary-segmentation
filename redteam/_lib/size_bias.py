"""How the held-out mIoU of the *unchanged* reference method moves with the
number of images the method chooses to list in its manifest.

Uses the per-image statistics of the 5000-image run (identical predictions to
the shipped reference on the shared images).  Writes redteam/size_bias.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/redteam/_lib")
from per_image_stats import load_or_compute, miou  # noqa: E402

ART = Path("/home/user/redteam/_artifacts")
TEST = [4, 5, 6, 7]


def n_classes(stats, idx) -> int:
    inter = stats["inter"][idx].sum(0)
    union = stats["gt"][idx].sum(0) + stats["pred"][idx].sum(0) - inter
    return int((union > 0).sum())


def main() -> None:
    s = load_or_compute(ART / "shortcut_full_val_more_images", ART / "stats_shortcut_full_val_more_images.npz")
    n = len(s["ids"])
    rows = []
    for N in [100, 250, 500, 1000, 2000, 3000, 4000, 5000]:
        idx = np.arange(min(N, n))
        t = idx[np.isin(s["buckets"][idx], TEST)]
        rows.append({
            "prefix_images": int(min(N, n)),
            "heldout_images": int(len(t)),
            "heldout_miou": miou(s, t),
            "heldout_classes_scored": n_classes(s, t),
            "all_listed_images_miou": miou(s, idx),
        })
    out = {
        "full_val_all_5000_miou": miou(s, np.arange(n)),
        "paper_radseg_mid_res_coco_stuff": 30.76,
        "by_prefix": rows,
    }
    Path("/home/user/redteam/size_bias.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
