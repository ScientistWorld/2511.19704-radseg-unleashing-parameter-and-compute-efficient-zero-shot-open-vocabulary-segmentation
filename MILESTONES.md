# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-28 00:11] - core_claim_plus
- Implemented and validated the released RADSeg algorithm on COCO-Stuff 164k validation using RADIOv3-B, dense SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and the paper-default prompt denoising path.
- Reproduced the central COCO-Stuff open-vocabulary segmentation claim on a 500-image validation subset: RADSeg reached 30.18 mIoU versus the paper's 30.76 mIoU reference, while preserving the 105M-parameter, one-vision-model efficiency constraint.
- Packaged method, baseline, evaluation, download, environment, and scoring scripts; `python3 validate.py --compare` passes.

### [2026-05-28 00:31] - core_claim_plus
- Audited the continuation workspace. The method code implements the paper's RADSeg computation rather than a surrogate: RADIOv3-B dense features, SigLIP2 CLS-adaptor language alignment, SCRA, SCGA, prompt-template text embeddings, sliding-window inference, and prompt denoising are present in `method/`.
- Confirmed scoring provenance from completed GPU job `17ffc411-fcb`, which generated 500 prediction artifacts and wrote `scoring/scores.json`; the reproduced 30.18 mIoU is numerically plausible against the paper's 30.76 reference and above the Trident-base constraint comparison.
- Fixed stale documentation in `briefing/method.md` and checked the satisfied constraint checklist in `scoring/CONSTRAINTS.md`.
