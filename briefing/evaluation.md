# Evaluation

## Metrics

The primary metric is mean Intersection over Union (mIoU), averaged over semantic classes that appear in the evaluated split. Parameter count and the number of vision encoders are constraint metrics: lower values are better because the paper claims improved accuracy without relying on large multi-model cascades.

## Baselines and Targets

This workspace evaluates COCO-Stuff 164k validation annotations paired with COCO 2017 validation images. The benchmark uses 171 semantic classes and the mid-resolution 2D open-vocabulary segmentation setting.

Reference values in `scoring/reference.json` include a representative prior baseline at 28.24 mIoU, the reproduced paper method target at 30.76 mIoU, and the paper's refined variant target at 32.45 mIoU. The simple constant-label baseline is included only as an evaluator sanity check.

## Evaluation Protocol

Methods write prediction artifacts under `outputs/<run_name>/` with a `manifest.json` and one compressed prediction mask per image. `scripts/evaluate.sh` reads those artifacts and computes metrics without importing from `method/`. The default reproduction evaluates a fixed prefix of COCO-Stuff validation images; pixels marked with the COCO-Stuff void label are ignored.
