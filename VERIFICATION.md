> Historical record from an earlier iteration (old manifest/npz evaluators). The current design is described in `HARDENING.md` and `briefing/evaluation.md`.

# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus` with a working RADSeg reproduction on a 500-image COCO-Stuff validation slice. The claimed result is numerically plausible: 30.18 mIoU versus the paper's 30.76 COCO-Stuff mid-resolution target, while preserving the key constraints of 105M vision-encoder parameters and one vision model. `python3 validate.py --compare` passed at the start of verification.

## Issues Found

- **Minor**: `briefing/evaluation.md`, a strict method-agnostic file, named the paper method and its refined variant directly.
- **Minor**: `scoring/DIRECTION.md` named the paper method in a high-level direction sentence.
- **Cosmetic**: Ignored pycache files and an unused old SigLIP2 giant download cache were present locally.

## Fixes Applied

- Reworded `briefing/evaluation.md` so it describes the task, dataset, protocol, and reference values without exposing method names or architectural details.
- Reworded `scoring/DIRECTION.md` to refer to the gym's evaluated problem rather than the paper method name.
- Removed ignored local pycache directories and the unused ignored SigLIP2 giant cache.
- Verified representative download URLs from `scripts/download.sh` with `curl -I -L --max-time 15`; all checked URLs returned HTTP 200.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents have a working reproduced method, scores, scripts, and documentation. From-scratch agents can use the method-agnostic problem definition, data loaders, and evaluator without importing or depending on `method/`. The main limitation is scale: the strongest reproduced score is on a fixed 500-image COCO-Stuff validation slice rather than the full benchmark or the optional refined variant.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: fixed 500-image COCO-Stuff slice; optional refined variant and broader datasets are not reproduced.
