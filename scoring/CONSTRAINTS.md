# Scientist Constraints

## Model Budget

Use no more than one primary vision encoder with no more than 125M vision-encoder parameters for the main `coco_objects_ovss` score. The paper's efficiency claim is central; switching to a huge encoder or a cascade of multiple foundation models would sidestep the claim.

## Data

Evaluate on the provided COCO 2017 validation object-mask slice. Do not train or tune on the selected validation images or their labels. No additional segmentation labels may be added for this benchmark.

## Evaluation

Predictions must be written in the artifact format consumed by `scripts/evaluate.sh`. The evaluator must remain method-agnostic and must not import from `method/`.

## Compliance Checklist

- [ ] Main score uses at most one vision encoder
- [ ] Main vision encoder has at most 125M parameters
- [ ] No extra segmentation annotations are used for the selected COCO validation images
- [ ] `scripts/evaluate.sh` runs without importing from `method/`
