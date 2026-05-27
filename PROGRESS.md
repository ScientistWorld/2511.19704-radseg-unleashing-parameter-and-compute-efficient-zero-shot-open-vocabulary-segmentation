# Progress

## What Works

- Paper analysis is complete enough to implement the core RADSeg pipeline.
- The released RADSeg and RADIO code are vendored under `method/` with local-loading patches for compute nodes without internet.
- Data utilities build COCO object semantic masks from COCO 2017 instance annotations without importing from `method/`.
- A simple majority-class baseline and a method-agnostic evaluator are implemented.
- Container and setup scripts install the Python dependencies needed by RADSeg, RADIO, COCO mask decoding, and evaluation.

## Results

The evaluator successfully scored the simple majority baseline on the 12-image smoke slice:

- Majority-person baseline: 0.62 mIoU, 0 parameters, 0 vision models

No RADSeg score is available yet. The next submitted job will retry RADSeg initialization with a pinned Transformers version.

Reference paper numbers used for comparison are the closest reported COCO-Stuff mid-resolution 2D results:

- Trident-base: 28.24 mIoU, 264M parameters, 3 vision models
- RADSeg: 30.76 mIoU, 105M parameters, 1 vision model
- RADSeg+: 32.45 mIoU, 125M parameters, 1 vision model

## Remaining

- Confirm the offline container can load RADIOv3 and SigLIP2 on the compute node.
- Inspect the first RADSeg scores and fix any runtime, preprocessing, or output-format issues.
- If the smoke job works, scale the benchmark beyond the initial small image count and decide whether to add SAM refinement for RADSeg+.

## Issues

- The original paper uses semantic segmentation datasets such as COCO-Stuff; this workspace starts with COCO 2017 object masks because those assets are available and portable here.
- The first run may expose model-name or adaptor-name mismatches between the RADSeg release and the current RADIO repository. The local code is patched for offline loading but still follows the released RADSeg computation.
- Job `6799bbf0-e79` failed with exit code 127 before any method computation: `scripts/baseline.sh` called `python`, but the container only had `python3`. Scripts now call `python3`, and the container installs `python-is-python3` for robustness.
- Job `f91c6c74-24d` reached `baseline/run_majority_coco.py` but failed when dumping `manifest.json` because `settings` included `Path` objects. Baseline and RADSeg manifest settings are now converted to JSON-safe values.
- Job `7dca943e-0be` completed the majority baseline and then failed during RADSeg model construction. The cause was dependency drift: unpinned `transformers` installed 5.9.0, which imports PyTorch APIs absent from `torch==2.4.0`. `environment/setup.sh` now pins `transformers==4.49.0`, the version family recorded in the SigLIP2 config.
- The majority baseline is now written to `scoring/baseline_scores.json` during smoke tests. The final `scoring/scores.json` is reserved for paper-reference methods, because `validate.py` requires method keys in `scores.json` to appear in `reference.json`.

## Deviations from Paper

- **Dataset**: The paper's closest reference result is COCO-Stuff semantic segmentation. This reproduction initially uses COCO 2017 object instance annotations converted to foreground semantic masks because COCO assets are available in the shared cache and can be redistributed through `scripts/download.sh`.
- **Scale**: The first submitted run uses a small fixed subset for smoke testing. The method and evaluator support larger image counts through `MAX_IMAGES`.
- **Variant**: The first method run implements RADSeg without SAM refinement. RADSeg+ remains a planned extension.
