# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

## Stop Justification
- Stopping at `core_claim_plus`: the core claim is reproduced on a non-trivial dense semantic benchmark and under the paper-default prompt-denoising setting. Higher milestones would require implementing the optional RADSeg+ SAM-refinement branch and broader multi-dataset tables.
