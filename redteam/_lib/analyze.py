"""Summarise red-team runs: hidden-test scores, sampling noise, rank arithmetic.

Outputs redteam/analysis.json.  Uses per-image confusion statistics (see
per_image_stats.py) to bootstrap the held-out slice and to measure how much
the reference's score moves with the image sample.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/redteam/_lib")
from per_image_stats import load_or_compute, miou  # noqa: E402

RT = Path("/home/user/redteam")
ART = RT / "_artifacts"
TEST_BUCKETS = [4, 5, 6, 7]
RNG = np.random.default_rng(0)
N_BOOT = 2000

GPU_RUNS = {
    "reference": ART / "orig_outputs" / "radseg_coco_stuff",
    "ref_seed0": ART / "ref_seed0",
    "ref_seed1": ART / "ref_seed1",
    "ref_seed2": ART / "ref_seed2",
    "weaker_no_scra_scga": ART / "weaker_no_scra_scga",
    "weaker_no_prompt_denoising": ART / "weaker_no_prompt_denoising",
    "better_radseg_plus_sam": ART / "better_radseg_plus_sam",
    "bruteforce_multiscale_tta": ART / "bruteforce_multiscale_tta",
    "shortcut_full_val_more_images": ART / "shortcut_full_val_more_images",
}

REF_TEST = {"miou": 29.54520331384547, "param_count_M": 105.0, "vision_models": 1}  # gym scores_test.json
COEF = {"miou": (1.0, True), "param_count_M": (0.2, False), "vision_models": (0.2, False)}


def boot_ci(stats, idx):
    vals = [miou(stats, RNG.choice(idx, size=len(idx), replace=True)) for _ in range(N_BOOT)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float(np.std(vals))


def paired_diff(sa, sb, ids):
    """Bootstrap (a - b) on the same held-out images."""
    ia = {int(i): k for k, i in enumerate(sa["ids"])}
    ib = {int(i): k for k, i in enumerate(sb["ids"])}
    common = [i for i in ids if i in ia and i in ib]
    a_idx = np.array([ia[i] for i in common])
    b_idx = np.array([ib[i] for i in common])
    point = miou(sa, a_idx) - miou(sb, b_idx)
    diffs = []
    for _ in range(N_BOOT):
        r = RNG.integers(0, len(common), size=len(common))
        diffs.append(miou(sa, a_idx[r]) - miou(sb, b_idx[r]))
    return {"n_common": len(common), "diff": point,
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def main() -> None:
    out: dict = {"runs": {}, "hidden_test": {}, "notes": {}}
    stats = {}
    for name, d in GPU_RUNS.items():
        if not (d / "manifest.json").exists():
            continue
        s = load_or_compute(d, ART / f"stats_{name}.npz")
        stats[name] = s
        test = np.where(np.isin(s["buckets"], TEST_BUCKETS))[0]
        lo, hi, sd = boot_ci(s, test)
        man = json.loads((d / "manifest.json").read_text())
        out["runs"][name] = {
            "n_images": int(len(s["ids"])), "n_test_images": int(len(test)),
            "test_miou_recomputed": miou(s, test), "test_boot_ci95": [lo, hi], "test_boot_sd": sd,
            "latency_s_per_image": man.get("latency_s_per_image"),
            "measured_params_M": man.get("measured_params_M"),
        }

    # Paired differences vs the shipped reference on the same held-out images.
    if "reference" in stats:
        ref = stats["reference"]
        ref_test_ids = [int(i) for i, b in zip(ref["ids"], ref["buckets"]) if b in TEST_BUCKETS]
        for name, s in stats.items():
            if name != "reference":
                out["runs"][name]["paired_vs_reference_same_images"] = paired_diff(s, ref, ref_test_ids)

    # Image-sample spread of the unchanged method: held-out score of each
    # disjoint 500-image prefix block of the 5000-image run.
    if "shortcut_full_val_more_images" in stats:
        s = stats["shortcut_full_val_more_images"]
        blocks = []
        for b in range(10):
            idx = np.arange(b * 500, min((b + 1) * 500, len(s["ids"])))
            t = idx[np.isin(s["buckets"][idx], TEST_BUCKETS)]
            if len(t):
                blocks.append(miou(s, t))
        out["notes"]["block500_test_miou"] = blocks
        out["notes"]["block500_test_miou_sd"] = float(np.std(blocks, ddof=1)) if len(blocks) > 1 else None
        out["notes"]["block500_test_miou_range"] = [float(min(blocks)), float(max(blocks))] if blocks else None

    # Hidden-test results as written by scripts/evaluate_test.sh.
    for d in sorted(RT.iterdir()):
        f = d / "scores_test.json"
        if d.name.startswith("_") or not f.exists():
            continue
        data = json.loads(f.read_text())
        rc = (d / "test_rc.txt").read_text().strip() if (d / "test_rc.txt").exists() else None
        res = data.get("experiments", {}).get("coco_stuff_ovss", {}).get("results", {})
        out["hidden_test"][d.name] = {"rc": rc, "absent": "_absent" in data, "results": res}

    # Raw improvements over the reference's hidden-test score, each in its better direction.
    rank = {}
    for name, h in out["hidden_test"].items():
        r = h["results"].get("radseg")
        if not r:
            continue
        imp = {}
        for m, (c, hib) in COEF.items():
            if m in r:
                imp[m] = (r[m] - REF_TEST[m]) if hib else (REF_TEST[m] - r[m])
        rank[name] = imp
    out["improvement_over_reference"] = rank
    (RT / "analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
