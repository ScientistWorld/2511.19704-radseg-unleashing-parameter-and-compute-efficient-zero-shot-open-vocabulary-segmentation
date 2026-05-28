# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-28 00:11] - core_claim_plus
- Implemented and validated the released RADSeg algorithm on COCO-Stuff 164k validation using RADIOv3-B, dense SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and the paper-default prompt denoising path.
- Reproduced the central COCO-Stuff open-vocabulary segmentation claim on a 500-image validation subset: RADSeg reached 30.18 mIoU versus the paper's 30.76 mIoU reference, while preserving the 105M-parameter, one-vision-model efficiency constraint.
- Packaged method, baseline, evaluation, download, environment, and scoring scripts; `python3 validate.py --compare` passes.
