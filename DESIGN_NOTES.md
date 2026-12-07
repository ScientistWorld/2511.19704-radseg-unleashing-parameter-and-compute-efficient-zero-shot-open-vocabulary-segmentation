> Historical record from an earlier iteration (old manifest/npz evaluators). The current design is described in `HARDENING.md` and `briefing/evaluation.md`.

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
- After the first real run, tightened resource-metric handling so unknown future methods cannot omit `param_count_M` or `vision_models` and receive a free zero-resource score. The built-in RADSeg reproduction and explicit constant/majority baselines keep deterministic fallbacks.

## Runtime Concerns For The Runner

- Jobs `84fe9926-a9d` and `a7ae80e2-b87` ran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` successfully on CPU. The second run confirmed the tightened resource-metadata checks do not change the current scores. RADSeg scored 28.20 train mIoU and 29.55 test mIoU; the constant-label baseline scored 0.08 train mIoU and 0.12 test mIoU.
- The hash split selected enough samples for the current artifacts: RADSeg has 201 train and 194 test images, while the constant-label baseline has 32 train and 34 test images.
- The new metrics should not saturate for realistic segmentation outputs, but constant-label baselines may still receive deceptively high `pixel_accuracy` on dominant categories; this is why `miou`, `mean_accuracy`, and `mean_precision` remain active.
- `param_count_M` and `vision_models` come from manifest fields when present. Future non-baseline methods must write these fields explicitly or the evaluator fails instead of assigning a misleading zero-resource score.
- `constant_person` is registered in `scoring/reference.json` only as a benchmark baseline identity, without paper/reference metric values. Its actual train/test numbers remain exclusively in the generated split score files.
