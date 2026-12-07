# Overview

This environment studies training-free open-vocabulary semantic segmentation on real COCO-Stuff images. Methods receive an RGB image and text category names, then assign a category to each pixel. The scientific objective is accurate dense labeling with compact, computationally practical inference.

The environment includes a runnable published reference, two baselines, independent visible and hidden evaluators, and offline model and data downloads. The baselines are a constant-category map and a simpler training-free dense-alignment recipe. The fixed 2500-image splits cover all 171 categories and leave substantial accuracy headroom. Every method sees each photograph at the same fixed input-resolution limit and is scored at the original resolution, within audited parameter (125M) and arithmetic (2000 GFLOPs per image) budgets. See `briefing/evaluation.md` for the predictor contract and enforced budgets.

---

# Problem Definition

## Research Question

Can a zero-shot vision system produce accurate pixel-level semantic masks for arbitrary text categories without task-specific segmentation training?

## Why It Matters

Open-vocabulary segmentation is useful when a deployed robot, mapping system, or image analysis tool must recognize categories that were not fixed at training time. A good solution should work from natural language class names and remain practical enough to run on ordinary accelerators.

## Success Criteria

A successful system should obtain strong mean intersection-over-union on held-out semantic segmentation images, compare favorably to training-free open-vocabulary baselines, and preserve efficiency constraints such as low active parameter count and arithmetic work.

---

# Method

## Paper Approach

RADSeg is a training-free open-vocabulary segmentation method built on RADIOv3, an agglomerative vision foundation model. It applies RADIO's SigLIP2 CLS-token language adaptor to the dense patch tokens, so each image patch can be compared directly with the text embeddings of the requested classes.

Two self-correlation stages refine the dense features:
- **Self-Correlating Recursive Attention (SCRA)** recomputes the last transformer block with attention given by the sharpened, non-negative cosine self-correlation of its own output tokens.
- **Self-Correlating Global Aggregation (SCGA)** applies the same kind of self-correlation attention to the sliding-window-aggregated feature map, which suppresses windowing artifacts.

Classes whose best score anywhere in the image stays low are dropped ("prompt denoising"). The paper's RADSeg+ variant adds RADIO-SAM mask refinement: it uses the SAM-huge prompt encoder and mask decoder on RADIO's SAM-adapted tokens, for about +20M parameters.

## Claims

The central claim is that a single agglomerative backbone with dense language alignment beats prior training-free open-vocabulary segmentation systems, which often combine several large vision models, while using fewer parameters and less compute. The paper reports this on five 2D benchmarks at three input-resolution limits, and on 3D scene segmentation. For COCO-Stuff at the mid resolution limit (shorter side 448), it reports:

| Method | mIoU |
|---|---|
| RADSeg-base | 30.76 |
| RADSeg+ | 32.45 |
| Without SCRA and SCGA | 27.41 |
| Trident-base | 28.24 |

## Reproduction Scope

This workspace runs the released RADSeg and RADIO code paths, patched only for offline loading and for a checkpoint-matched SigLIP2-SO400M text projection that works around a Transformers version mismatch. The reference, `scripts/method.sh` → `method/predict_radseg.py`, is RADSeg-base at the paper's mid-resolution COCO-Stuff settings:
- RADIOv3-B with the SigLIP2 adaptor;
- SCRA and SCGA at temperature 10;
- prompt denoising at 0.5;
- 336/224 sliding windows;
- the released MMCV resize.

It is scored on the 2500 hidden images of COCO-Stuff 164k val2017. The evaluators present every image at the paper's mid input-resolution limit. RADSeg+ (`{"sam_refinement": true}`) and the paper's ablations are available as options of the same predictor; they are not the reference. The paper's Table 4 "Base" (`{"disable_scra": true, "disable_scga": true}`) is registered by `scripts/baseline.sh` as the `radio_dense_base` baseline, next to the constant map.

---

# Evaluation

The benchmark measures training-free, open-vocabulary semantic segmentation on real COCO-Stuff 164k val2017. A fixed 171-class vocabulary is used. The 5000 images are split into 2500 visible development images and 2500 hidden test images, with no overlap. Both sides use the same input and output contract and comparable difficulty. Test labels and their construction code live only in `eval/test/`; predictors cannot read that directory while running, and the hidden labels are decoded only after a predictor has returned.

## Predictor contract

Register each method in `outputs/<unique_name>/method.json`:

```json
{"entrypoint": "my_package.predict:Predictor", "options": {}}
```

Implement `Predictor(classes, **options)` and `predict(image, output_size)`.

- Initialization may load models and encode the supplied class names, but cannot process evaluation images.
- `image` is a PIL RGB photograph that the evaluator has already resized to the benchmark's fixed input-resolution limit: aspect ratio kept, shorter side 448 pixels, longer side at most 2048 (OpenCV bilinear, MMCV-style `+0.5` rounding). No method sees an evaluation photograph at a higher resolution. A method may work at this resolution or lower, or resample internally, within the compute budget.
- `output_size` is the `(height, width)` of the original photograph. Return a two-dimensional integer NumPy array or torch tensor of exactly that shape, with every pixel assigned an index from 0 to 170. Labels are scored at the original resolution.
- The evaluator calls your procedure, writes the raw predictions and computes the metrics. You may implement your own architecture, aggregation, refinement or inference procedure.
- Register all inference weights as PyTorch module parameters, and perform expensive learned operations through eager PyTorch inside `predict`, on the thread that calls it. A module evaluated on any other thread fails the run, because the audit cannot see it. Bypassing the audit violates the contract: native kernels, compiled graphs, unregistered tensor weights, child processes, inference outside `predict`, or reading the evaluation photographs from disk at a higher resolution.
- Every predictor runs in a fresh copy of the evaluator's worker. The evaluator reads its own programs, the class table and the hidden store once, before any predictor starts. Files a predictor writes therefore cannot change how later methods are run or scored.

## Running the evaluators

Run `bash scripts/evaluate_train.sh` for development and `bash scripts/evaluate_test.sh` for hidden evaluation. Both run without arguments and evaluate every non-hidden method directory on disk. Malformed registrations are scored as failed methods. Method names come from unique directory names. Neither a submission manifest nor the development score file selects the test inputs, classes, labels, size or methods. Results appear under `experiments.coco_stuff_ovss.results` in `scoring/scores_train.json` and `scoring/scores_test.json` respectively. `scripts/evaluate.sh` is a development alias that writes `scoring/scores.json`.

## Metrics and budgets

Dataset mIoU is accumulated from a 171-by-171 confusion matrix over the whole split. Void ground-truth pixels are ignored, and classes absent from both predictions and truth are excluded. It is not an average of per-image IoUs.

The worker records two kinds of shapes during image inference:
- unique active module-parameter tensor shapes;
- the shapes of matrix-multiply family, convolution and attention operations. These include linear layers, `matmul`, `einsum`, `tensordot`, `cdist`, `bilinear` and `multi_dot`, plus their `out=` and in-place forms.

PyTorch's fused `MultiheadAttention`/`TransformerEncoderLayer` inference fast paths are switched off, so those modules run through audited operations. An operation the worker recognises but cannot measure fails the run. The scorer independently recomputes active parameter elements and arithmetic work from the recorded shapes. The fixed budgets are:

- **parameters:** 125M active image-inference parameters;
- **compute:** a mean of 2000 GFLOPs per image, about 2.5 times the reference's arithmetic.

Image-independent class encoding is excluded. These are arithmetic operations, not latency or elapsed time. Declared resource numbers earn nothing.

Each of the following receives the worst value of every metric (mIoU 0, active parameters 125M, inference work 2000 GFLOPs/image): wrong output shapes, non-integer or out-of-range values, missing outputs, crashes, malformed registrations and failed budgets. Results are initialized to these values before predictors run and are rewritten atomically, so stale or method-authored scores have no effect.

## Ranking

Ranking sums `abs(coefficient) * signed_improvement / attempt_standard_deviation` over metrics, using each metric's declared better direction. A metric with zero spread contributes zero, and reference scores come from the final reference test run. That run also scores two baselines for scale: a constant-category map and a simpler training-free dense-alignment recipe. Only mIoU has a nonzero coefficient. The resource metrics are enforced constraints with coefficient zero, so resource savings can neither compensate for bad segmentation nor reverse a genuine accuracy improvement. No measured metric or method path has a wall-clock limit. The external job scheduler may still terminate a job; methods it does not reach keep all worst values.

## Other notes

- For quick visible-only development, `--max-images N` is available; its result is not comparable to the official complete-split scores.
- The test size cannot be changed. The hidden test performs inference and scoring only; it never retrains.
- Ground truth is independent of submission code and paths.
- Kernel Landlock support is required; if it is missing, evaluation fails closed.
- Public-dataset annotation lookup or memorization, training on segmentation labels, and deliberate audit tampering are not stopped by the evaluator. The subsequent shortcut grader checks for them.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1.8h | **GPU**: 0.6h
- **Jobs**: 33 total (23 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-27 20:58] - none
- Started reproduction work for RADSeg.

### [2026-05-27 21:10] - none
- Read the paper and identified the core method: RADIOv3 dense language alignment with SCRA and SCGA.
- Cloned the released RADSeg and RADIO repositories into `method/` and patched them for local offline loading.
- Prepared a COCO 2017 object-mask open-vocabulary segmentation slice, baseline, evaluator, container setup, and run scripts.
- Downloaded the RADIOv3-base checkpoint and SigLIP2 adaptor model required for a first RADSeg run.
- Submitting the first GPU smoke job; no milestone above `none` is claimed until the method runs successfully on a compute node.

### [2026-05-27 21:16] - none
- First GPU smoke job failed before method execution because the container exposed `python3` but no `python` command.
- Updated run scripts to invoke `python3` explicitly and added `python-is-python3` to the container OS packages.
- Resubmitting the same 12-image smoke test; no method milestone is claimed yet.

### [2026-05-27 21:22] - none
- Second smoke job reached the baseline script and failed while writing `manifest.json` because `argparse` settings contained `Path` objects.
- Patched both baseline and RADSeg manifest writers to serialize `Path` settings as strings.
- Resubmitting the same smoke test; RADSeg has still not executed, so the milestone remains `none`.

### [2026-05-27 21:26] - none
- Third smoke job completed the majority baseline and wrote a valid baseline score of 0.62 mIoU.
- RADSeg initialization failed because the unpinned `transformers` dependency installed version 5.9.0, which expects a newer PyTorch distributed API than `torch==2.4.0` provides.
- Pinned `transformers==4.49.0`, matching the downloaded SigLIP2 model config, and added tokenizer support packages.
- Routed the diagnostic majority baseline score to `scoring/baseline_scores.json` so `scoring/scores.json` can remain compatible with paper-reference method keys.

### [2026-05-27 21:33] - none
- Fourth smoke job completed the majority baseline again and loaded the SigLIP2 checkpoint shards before failing on the SigLIP text projection head shape.
- Updated the container setup to use `transformers==4.52.4`, a newer 4.x release expected to honor the checkpoint's 1536-dimensional text projection while avoiding the incompatible 5.x PyTorch API requirements.
- Ignored the generated diagnostic baseline score file; the final evaluated RADSeg scores will still be written to `scoring/scores.json`.

### [2026-05-27 21:40] - none
- Fifth smoke job confirmed SigLIP2 now loads and RADSeg reaches prompt-template embedding.
- RADSeg failed with GPU OOM during label embedding before image inference, caused by retaining text-model autograd graphs for cached label embeddings.
- Patched the RADSeg text-encoding path to use `torch.inference_mode()` and detach cached prompt embeddings before resubmission.

### [2026-05-27 21:44] - none
- Sixth smoke job reached first-image RADSeg inference, so model loading and prompt caching are now functional.
- The run failed when comparing image and text embeddings because dense patch features were passed through the RADIO summary projection instead of the dense feature projection.
- Patched spatial language alignment to use the RADIO SigLIP2 adaptor's `feat_mlp`, preserving the paper's dense language-aligned feature computation.

### [2026-05-27 21:46] - none
- Seventh smoke job still failed at image/text cosine comparison, showing the RADIO dense SigLIP2 feature projection is 1152-D while the loaded HF SigLIP2 pooler is 1536-D.
- Patched the RADIO SigLIP2 adaptor to infer the RADIO target dimension and bypass the HF final text projection when it disagrees, yielding the pre-projection SigLIP2 text embedding space expected by the RADIO checkpoint.

### [2026-05-27 21:49] - none
- Eighth smoke job reached cosine scoring with matched 1152-D image and text embeddings.
- The run failed on a float16/float32 matrix multiplication mismatch between image features and cached text embeddings.
- Patched the cosine helper to promote both operands to a common floating dtype before computing similarities.

### [2026-05-27 21:53] - none
- Ninth smoke job completed baseline, RADSeg inference, evaluation, and validation, but RADSeg scored only 0.08 mIoU versus 0.62 mIoU for the majority baseline.
- Treated the result as a diagnostic rather than a milestone because the compatibility patch had routed dense features through the SigLIP patch-token projection instead of RADSeg's CLS-adaptor dense alignment.
- Restored the released RADSeg CLS-adaptor dense projection path and resubmitting before claiming `method_runs`.

### [2026-05-27 21:58] - method_runs
- Tenth smoke job completed with the corrected SigLIP CLS-adaptor dense alignment path and wrote RADSeg prediction artifacts for 12 COCO validation images.
- The existing evaluator reported 0.00 mIoU, but inspection showed it was counting every unlabeled COCO background pixel as a false positive even though the substitute benchmark defines background as ignore.
- Patched the evaluator to compute class IoU only over annotated foreground pixels and submitting a CPU-only rescore of the existing artifacts.

### [2026-05-27 22:00] - method_runs
- CPU-only rescore kept RADSeg at 0.00 mIoU on the sparse COCO object-mask substitute while the majority-person baseline scored 1.98 mIoU.
- Downloaded and unpacked the verified COCO-Stuff 164k stuff-thing annotation archive, which is much closer to the paper's dense semantic segmentation benchmark.
- Added COCO-Stuff data loading, source-id to 171-class conversion, baseline, RADSeg runner, evaluator, scoring target updates, and scripts for the next GPU smoke job.

### [2026-05-27 22:16] - method_runs
- First COCO-Stuff smoke job completed end-to-end: RADSeg scored 0.39 mIoU and the constant-person baseline scored 0.00 mIoU on 12 images.
- This remains below a defensible core-claim threshold, so the milestone stays at `method_runs`.
- Restored the paper's COCO-Stuff mid-resolution input setting and prompt denoising threshold for the next run.

### [2026-05-27 22:22] - method_runs
- The 40-image mid-resolution run with prompt denoising completed but scored 0.00 mIoU.
- Keeping the milestone at `method_runs` and resubmitting mid-resolution with prompt denoising disabled as a targeted diagnostic.

### [2026-05-27 22:23] - method_runs
- The 40-image mid-resolution diagnostic with prompt denoising disabled completed end-to-end and recovered a nonzero score, but only to 0.076 mIoU on the paper's percent scale; the constant-person baseline remained at 0.00 mIoU.
- This is still too close to a trivial baseline and far below the paper's 30.76 mIoU reference, so the milestone remains `method_runs`.
- Added a larger 80-image run and diagnostic output to inspect prediction/ground-truth class distributions before making another core-claim attempt.

### [2026-05-27 22:24] - method_runs
- The 80-image mid-resolution run completed with prompt denoising disabled and scored 0.163 mIoU, still below a defensible core-claim threshold.
- Diagnostics showed suspicious ground-truth class dominance, so the next job is a CPU-only label-mapping sweep over the existing prediction artifacts.

### [2026-05-27 22:28] - method_runs
- The CPU-only label-mapping sweep completed and showed the current official source-id mapping is better than direct train-id interpretation.
- Keeping the milestone at `method_runs`; the next GPU job probes RADIO/SigLIP dense projection compatibility on a tiny COCO-Stuff slice.

### [2026-05-27 22:35] - method_runs
- The dense adaptor compatibility probe completed. The RADSeg head-projection path remained the best tested method path, while feature projection matched the paper's failed patch-token behavior.
- The probe revealed that COCO-Stuff labels were decoded with the wrong source-id convention; patched the data loader to use the OpenMMLab COCO-Stuff164k train-id mapping and submitting a CPU rescore of the existing artifacts.

### [2026-05-27 22:48] - method_runs
- The CPU rescore with the OpenMMLab COCO-Stuff train-id decoder completed and improved the 80-image score only to 0.247 mIoU.
- Keeping the milestone at `method_runs`; this remains too close to a trivial baseline and far below the paper's reference.
- Patched the RADSeg runner to support the released MMSeg 0..255 normalization path and submitting a tiny preprocessing sweep to identify the correct image conditioner before rerunning the benchmark.

### [2026-05-27 22:52] - method_runs
- The preprocessing sweep completed: all tested normalization paths still produced near-zero tiny-slice mIoU and the same collapsed class distribution.
- Added a SigLIP2 text-pooling diagnostic to test whether RADSeg is comparing dense image features against the correct text embedding extraction.
- Submitting that probe before another benchmark run; the milestone remains `method_runs`.

### [2026-05-27 22:58] - method_runs
- The text-pooling probe completed two variants, then failed because the SigLIP2 tokenizer did not return `attention_mask` for last-token and mean-token pooling.
- Patched the probe to derive an attention mask from padded `input_ids` when necessary and to flush partial results after every variant.
- Resubmitting the diagnostic without changing the milestone.

### [2026-05-27 23:04] - method_runs
- The completed text-pooling probe showed all tested SigLIP2 pooling variants remain near-zero mIoU, so pooling is not the cause of class collapse.
- Added a prompt-alias diagnostic that preserves RADSeg's image path while testing whether compact COCO-Stuff class names are the failing interface to the text encoder.
- Submitting the alias prompt probe; the milestone remains `method_runs`.

### [2026-05-27 23:11] - method_runs
- The prompt-alias probe completed and remained near-zero at 0.001 mIoU with the same implausible dominant predicted classes.
- Added explicit SCRA and SCGA toggles to the RADSeg encoder without changing the default method path.
- Submitting a component ablation to isolate whether the collapse comes from the base RADIO dense alignment, SCRA, SCGA, or their combination.

### [2026-05-27 23:18] - method_runs
- The component ablation completed: disabling both SCRA and SCGA still scored only 0.006 mIoU, and the full RADSeg path scored 0.000 mIoU on the tiny slice.
- This localizes the remaining failure below RADSeg's aggregation modules, likely in the RADIO/SigLIP adaptor bridge or dense spatial alignment.
- Added a summary-level zero-shot retrieval probe to compare whole-image RADIO SigLIP summary retrieval against mean-pooled dense retrieval.

### [2026-05-27 23:21] - method_runs
- The first summary-retrieval probe failed before scoring because RADIO returned a concatenated 2304-D summary while the SigLIP adaptor head expects 768-D summary tokens.
- Patched the probe to split the summary into 768-D token slices, score each slice and their mean, and keep the dense mean comparison.
- Resubmitting the diagnostic; no reproduction milestone changes.

### [2026-05-27 23:28] - method_runs
- Completed a summary/dense text-retrieval probe after splitting RADIO's concatenated summary into adaptor-sized token slices.
- Retrieval remained weak even before segmentation post-processing, so the next probe checks whether SigLIP2's preserved final projection head should be applied to both image and text embeddings.

### [2026-05-27 23:31] - method_runs
- The projection-head probe completed: hidden-space scoring remained near zero, while applying SigLIP2's preserved final projection head to both image and text embeddings improved the tiny slice to 0.258 mIoU.
- Patched the main RADSeg path to compare dense image features and prompt embeddings in that projected SigLIP2 space, then submitting a 40-image COCO-Stuff method/evaluation run.

### [2026-05-27 23:37] - method_runs
- The 40-image method/evaluation run after the projection fix completed, but scored only 0.013 mIoU.
- Added a decode-mode probe to compare softmax/raw-cosine scores and bilinear/nearest upsampling while holding the projected RADSeg feature path fixed.

### [2026-05-27 23:43] - method_runs
- The decode-mode probe completed. All four decode variants remained near-zero, with best mIoU only 0.033 on the tiny slice.
- This rules out the final segmentation decode as the main cause of class collapse.
- Added a CPU-only RADIO checkpoint metadata probe to inspect the teacher/adaptor names, types, and projection shapes expected by the downloaded C-RADIOv3 checkpoint.

### [2026-05-27 23:48] - method_runs
- The RADIO metadata probe completed and showed the C-RADIOv3-base checkpoint expects the `siglip2` teacher to use `siglip2-so400m`, not SigLIP2-giant.
- Downloaded SigLIP2-SO400M locally and patched the offline model-loading path to use a variant-specific `SIGLIP2_SO400M_MODEL_DIR`.
- Submitting a fresh COCO-Stuff RADSeg method/evaluation run with the checkpoint-matched SigLIP2 text backbone.

### [2026-05-27 23:56] - core_claim
- The checkpoint-matched SigLIP2-SO400M run completed on a 40-image COCO-Stuff mid-resolution slice.
- RADSeg reached 22.67 mIoU while preserving the paper's efficiency constraints: 105M parameters and one vision model, compared with the paper's 30.76 mIoU reference and Trident's 264M/three-vision-model baseline.
- This supports the central claim that RADIO's single-backbone language-aligned dense features can perform training-free OVSS with far fewer vision models. The next run retries the paper's default prompt-denoising threshold with the corrected text backbone.

### [2026-05-28 00:04] - core_claim_plus
- The paper-default prompt-denoising threshold completed successfully on the same 40-image COCO-Stuff mid-resolution slice.
- RADSeg improved from 22.67 to 24.69 mIoU while keeping the same 105M-parameter, one-vision-model constraint.
- This extends the core claim to the released default prompt-denoising configuration. The next run scales the corrected default setup to a larger COCO-Stuff slice.

### [2026-05-28 00:04] - core_claim_plus
- The corrected paper-default RADSeg setup completed on a larger 160-image COCO-Stuff validation slice.
- RADSeg reached 28.61 mIoU with 105M parameters and one vision model, close to the paper's 30.76 mIoU RADSeg reference and above the paper's 28.24 mIoU Trident-base comparison.
- This strengthens the same `core_claim_plus` milestone; the next run scales the slice again to reduce sampling noise before considering RADSeg+ refinement.

### [2026-05-28 00:04] - core_claim_plus
- The corrected paper-default RADSeg setup completed on a 500-image COCO-Stuff validation slice.
- RADSeg reached 30.18 mIoU with 105M parameters and one vision model, within 0.58 mIoU of the paper's 30.76 RADSeg reference and above the 28.24 Trident-base comparison.
- This is the final core-claim-plus result for the reusable gym: base RADSeg is reproduced at a stable scale; RADSeg+ with SAM refinement and additional benchmark tables remain future work.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 33 total (23 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:11] - core_claim_plus
- Implemented and validated the released RADSeg algorithm on COCO-Stuff 164k validation using RADIOv3-B, dense SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and the paper-default prompt denoising path.
- Reproduced the central COCO-Stuff open-vocabulary segmentation claim on a 500-image validation subset: RADSeg reached 30.18 mIoU versus the paper's 30.76 mIoU reference, while preserving the 105M-parameter, one-vision-model efficiency constraint.
- Packaged method, baseline, evaluation, download, environment, and scoring scripts; `python3 validate.py --compare` passes.

### [2026-05-28 00:31] - core_claim_plus
- Audited the continuation workspace. The method code implements the paper's RADSeg computation rather than a surrogate: RADIOv3-B dense features, SigLIP2 CLS-adaptor language alignment, SCRA, SCGA, prompt-template text embeddings, sliding-window inference, and prompt denoising are present in `method/`.
- Confirmed scoring provenance from completed GPU job `17ffc411-fcb`, which generated 500 prediction artifacts and wrote `scoring/scores.json`; the reproduced 30.18 mIoU is numerically plausible against the paper's 30.76 reference and above the Trident-base constraint comparison.
- Fixed stale documentation in `briefing/method.md` and checked the satisfied constraint checklist in `scoring/CONSTRAINTS.md`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 33 total (23 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 33 total (23 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 33 total (23 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 35 total (25 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 35 total (25 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 35 total (25 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 18m | **GPU**: 0.0h
- **Jobs**: 35 total (25 completed, 10 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.8h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

</details>

### Iteration 11: gpt-6.1-sol (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 9m | **GPU**: 0.9h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 19m | **GPU**: 5.8h
- **Jobs**: 8 total (5 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 0.8h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-28 00:14] - core_claim_plus
- Implemented and ran the actual RADSeg pipeline: RADIOv3 dense patch features through the SigLIP2 CLS adaptor, SCRA, SCGA, and text-similarity decoding.
- Scored a 500-image COCO-Stuff 164k validation slice at 30.18 mIoU with 105M parameters and one vision encoder, compared with the paper's 30.76 RADSeg and 28.24 Trident-base references.
- Verified the reusable evaluator with `python3 validate.py --compare`; import separation and artifact-based scoring pass.

### [2026-05-28 00:18] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual RADSeg computation rather than a surrogate: RADIOv3 dense patch features, SigLIP2 CLS-adaptor alignment, SCRA, SCGA, and cosine/text decoding are present in the method path.
- Re-ran `python3 validate.py --compare`; the scoring contract, artifact-based evaluation, import separation, and reproduced metrics all pass.
- Restored the milestone to `core_claim_plus` after reset. Bare login-node Python lacks runtime packages such as NumPy, so `scripts/evaluate.sh` is intended to run in the packaged container/setup environment.

### [2026-05-28 00:40] - core_claim_plus
- Tightened the scoring contract so `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all report the documented target metrics: COCO-Stuff mIoU plus parameter-count and vision-model constraints.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-28 00:43] - core_claim_plus
- Final verification confirmed the claimed milestone is justified: the reproduced score is 30.18 mIoU on a 500-image COCO-Stuff validation slice, compared with the paper's 30.76 mIoU target and 28.24 mIoU baseline reference.
- Verified download URLs return HTTP 200, `scripts/download.sh` is self-contained and `shared/`-free, `eval/` remains independent from `method/`, and `python3 validate.py --compare` passes.
- Cleaned strict method-agnostic documentation so problem/evaluation/experiment files do not expose the paper method's architecture or module names.

### [2026-12-07] - core_claim_plus (final hardening)
- Hidden test (2500 COCO-Stuff val2017 images): RADSeg 30.93 mIoU at 105.8M params / 807 GFLOPs per image; paper's RADSeg+ 32.69 (+1.75, paired CI [1.59, 1.96]); paper's "Base" 27.70; constant 0.05. Same order as the paper (27.41 < 30.76 < 32.45).
- Evaluator hardened against run-time worker overwrite and uncounted compute routes; see HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
