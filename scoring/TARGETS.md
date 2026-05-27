# Evaluation Targets

## Primary: coco_stuff_ovss

Tests whether an open-vocabulary segmentation system can assign correct dense semantic labels to COCO-Stuff validation pixels from text class names.

- **Metric**: `miou` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: coco_stuff_ovss

Tracks whether segmentation quality is achieved without scaling to larger or multi-encoder vision systems.

- **Metrics**: `param_count_M` and `vision_models` (lower is better)
- **Run**: `bash scripts/evaluate.sh`
