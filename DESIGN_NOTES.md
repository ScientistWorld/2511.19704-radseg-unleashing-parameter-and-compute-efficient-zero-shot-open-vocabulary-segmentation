# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed the evaluators score method-produced prediction artifacts from `outputs/*/manifest.json` and `.npz` prediction files, rather than importing or rerunning `method/`.
- Confirmed `eval/train/` and `eval/test/` do not cross-import each other.
- Confirmed `scripts/evaluate_test.sh` invokes `eval/test/` and writes `scoring/scores_test.json`; `scripts/evaluate_train.sh` invokes `eval/train/` and writes `scoring/scores_train.json`.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changed

- Fixed the most important design weakness in the first pass: the visible slice used the first half of sorted image ids, which made the held-out complement easy to infer. Train/test now use disjoint salted hash buckets, with two buckets intentionally unused so non-train samples do not exactly identify the held-out test slice.
- Added metric triangulation to both train and test evaluators:
  - `pixel_accuracy` catches common-region collapse that mIoU alone can hide.
  - `mean_accuracy` measures class-balanced recall and catches overly conservative predictions.
  - `mean_precision` measures class-balanced precision and catches over-prediction shortcuts.
- Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`.
- Made `scripts/evaluate_test.sh` self-contained for held-out final runs: it now discovers run directories from disk, using `scores_train.json` or `scores.json` only as optional method filters.

## Runtime Concerns For The Runner

- The new hash split was checked statically only; the runner should watch for very small artifacts where a 40/40/20 bucket split could select too few samples. The current COCO-Stuff RADSeg artifact has 500 samples, so this should be fine for the main experiment.
- The new metrics should not saturate for realistic segmentation outputs, but constant-label baselines may still receive deceptively high `pixel_accuracy` on dominant categories; this is why `miou`, `mean_accuracy`, and `mean_precision` remain active.
- `param_count_M` and `vision_models` come from manifest fields when present, with a RADSeg fallback. Future methods should write these fields explicitly to avoid being scored as zero-resource by omission.
