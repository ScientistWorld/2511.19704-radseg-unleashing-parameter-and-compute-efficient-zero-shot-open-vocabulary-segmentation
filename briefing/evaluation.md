# Evaluation

## Metrics

The primary metric is mean Intersection over Union (mIoU), averaged over semantic classes that appear in the evaluated split. Parameter count and the number of vision encoders are constraint metrics: lower values are better because the paper claims improved accuracy without relying on large multi-model cascades.

## Baselines and Targets

The paper reports 2D open-vocabulary segmentation on PASCAL Context, PASCAL VOC, COCO-Stuff, ADE20K, and Cityscapes, with the main comparison using mid-resolution inputs. The closest paper reference for this reproduction is the COCO-Stuff mid-resolution result: Trident-base at 28.24 mIoU, RADSeg at 30.76 mIoU, and RADSeg+ at 32.45 mIoU.

This workspace evaluates an accessible COCO 2017 object-mask slice because COCO images and instance annotations are already available in the shared data cache. The replacement uses the same kind of open-vocabulary semantic mask prediction, but the labels are COCO object categories rather than COCO-Stuff categories.

## Evaluation Protocol

Methods write prediction artifacts under `outputs/<run_name>/` with a `manifest.json` and one compressed prediction mask per image. `scripts/evaluate.sh` reads those artifacts and computes metrics without importing from `method/`. The default reproduction evaluates a fixed prefix of COCO 2017 validation images with at least two non-crowd object annotations; background pixels are ignored.
