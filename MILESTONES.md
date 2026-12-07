# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

### [2026-12-07] - core_claim_plus (final hardening)
- Hidden test (2500 COCO-Stuff val2017 images): RADSeg 30.93 mIoU at 105.8M params / 807 GFLOPs per image; paper's RADSeg+ 32.69 (+1.75, paired CI [1.59, 1.96]); paper's "Base" 27.70; constant 0.05. Same order as the paper (27.41 < 30.76 < 32.45).
- Evaluator hardened against run-time worker overwrite and uncounted compute routes; see HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim_plus`.
