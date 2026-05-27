# Evaluation Targets

## Primary: coco_objects_ovss

Tests whether an open-vocabulary segmentation system can assign correct semantic object labels to COCO validation pixels from text class names.

- **Metric**: `miou` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Constraint: coco_objects_ovss

Tracks whether segmentation quality is achieved without scaling to larger or multi-encoder vision systems.

- **Metrics**: `param_count_M` and `vision_models` (lower is better)
- **Run**: `bash scripts/evaluate.sh`
