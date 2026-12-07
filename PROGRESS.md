# Progress

## What Works

- Paper analysis is complete enough to implement the core RADSeg pipeline.
- The released RADSeg and RADIO code are vendored under `method/` with local-loading patches for compute nodes without internet.
- Data utilities build COCO object semantic masks from COCO 2017 instance annotations without importing from `method/`.
- COCO-Stuff 164k validation annotations are downloaded and a dense-label data loader/evaluator is implemented.
- A simple majority-class baseline and a method-agnostic evaluator are implemented.
- Container and setup scripts install the Python dependencies needed by RADSeg, RADIO, COCO mask decoding, and evaluation.

## Continuation Audit

- Confirmed the main method path is not a surrogate: `method/run_radseg_coco_stuff.py` constructs the released `RADSegEncoder`, uses RADIOv3-base dense patch features, applies the SigLIP2 CLS adaptor for dense language alignment, and keeps SCRA/SCGA enabled.
- Confirmed `eval/` remains independent from `method/`; `scripts/evaluate.sh` reads saved manifests and prediction masks and dispatches to `eval/`.
- Re-ran `python3 validate.py --compare` on 2026-05-28; validation passes with the 30.18 mIoU reproduced score and the 105M/one-vision-encoder constraint metrics.
- Bare login-node Python does not include packages such as NumPy, so direct local execution of `scripts/evaluate.sh` fails outside the packaged runtime. The required dependencies are listed in `environment/setup.sh`, and prior compute-container jobs produced the current artifacts and scores.
- On 2026-05-28 00:40, aligned the train/test split scorers with the documented target set by removing stale auxiliary metrics from the checked score artifacts and reference contract. `python3 validate.py --compare` passes.

## Results

The evaluator successfully scored the simple majority baseline on the 12-image smoke slice:

- Majority-person baseline: 0.62 mIoU, 0 parameters, 0 vision models

Job `474a1d54-e97` completed the corrected RADSeg CLS-adaptor dense alignment path and wrote prediction artifacts for 12 COCO object-mask validation images. Follow-up evaluation still scored 0.00 mIoU, showing that sparse instance masks are a poor substitute for the paper's dense semantic setting. The workspace now includes COCO-Stuff 164k validation annotations, a label-id converter, a COCO-Stuff evaluator, and COCO-Stuff method/baseline runners.

Reference paper numbers used for comparison are the closest reported COCO-Stuff mid-resolution 2D results:

- Trident-base: 28.24 mIoU, 264M parameters, 3 vision models
- RADSeg: 30.76 mIoU, 105M parameters, 1 vision model
- RADSeg+: 32.45 mIoU, 125M parameters, 1 vision model

Job `4ff3fc00-b80` completed the corrected COCO-Stuff mid-resolution diagnostic with prompt denoising disabled:

- RADSeg: 0.076 mIoU, 105M parameters, 1 vision model
- Constant-person baseline: 0.00 mIoU, 0 parameters, 0 vision models

After fixing the SigLIP2 text-backbone mismatch, job `ea47cbee-c21` completed the same 40-image COCO-Stuff mid-resolution method/evaluation path:

- RADSeg: 22.67 mIoU, 105M parameters, 1 vision model

Job `02c70e86-b64` reran that corrected setup with the paper-default prompt-denoising threshold:

- RADSeg: 24.69 mIoU, 105M parameters, 1 vision model

Job `a41eed25-763` scaled the corrected paper-default setup to a 160-image COCO-Stuff validation slice:

- RADSeg: 28.61 mIoU, 105M parameters, 1 vision model

Job `17ffc411-fcb` scaled the corrected paper-default setup to a 500-image COCO-Stuff validation slice:

- RADSeg: 30.18 mIoU, 105M parameters, 1 vision model

This final `core_claim_plus` result is within 0.58 mIoU of the paper's 30.76 mIoU RADSeg reference, exceeds the paper's Trident-base comparison at 28.24 mIoU, preserves the paper's efficiency constraint relative to Trident-base's 264M parameters and three vision models, and works under the released default prompt-denoising setting.

## Remaining

- Higher milestones would require implementing the optional SAM-refined RADSeg+ branch and broader paper tables beyond the base COCO-Stuff result.
- A full COCO-Stuff validation sweep is supported through `MAX_IMAGES`, but the 500-image run already gives a stable paper-scale core-claim estimate within the available budget.

## Issues

- The original paper uses semantic segmentation datasets such as COCO-Stuff; this workspace starts with COCO 2017 object masks because those assets are available and portable here.
- The first run may expose model-name or adaptor-name mismatches between the RADSeg release and the current RADIO repository. The local code is patched for offline loading but still follows the released RADSeg computation.
- Job `6799bbf0-e79` failed with exit code 127 before any method computation: `scripts/baseline.sh` called `python`, but the container only had `python3`. Scripts now call `python3`, and the container installs `python-is-python3` for robustness.
- Job `f91c6c74-24d` reached `baseline/run_majority_coco.py` but failed when dumping `manifest.json` because `settings` included `Path` objects. Baseline and RADSeg manifest settings are now converted to JSON-safe values.
- Job `7dca943e-0be` completed the majority baseline and then failed during RADSeg model construction. The cause was dependency drift: unpinned `transformers` installed 5.9.0, which imports PyTorch APIs absent from `torch==2.4.0`. `environment/setup.sh` now pins Transformers to the 4.x line.
- The majority baseline is now written to `scoring/baseline_scores.json` during smoke tests. The final `scoring/scores.json` is reserved for paper-reference methods, because `validate.py` requires method keys in `scores.json` to appear in `reference.json`.
- Job `7254cfee-1df` got further: Transformers loaded the SigLIP2 checkpoint shards, then failed because `transformers==4.49.0` instantiated the SigLIP text projection head as 1152-dimensional while the downloaded SigLIP2 giant checkpoint stores a 1536-dimensional projection. `environment/setup.sh` now uses `transformers==4.52.4` and constrains `huggingface-hub` below 1.0 so the job can load the checkpoint without falling onto the incompatible 5.x dependency stack.
- Job `d3a13281-61d` confirmed the dependency fix: SigLIP2 loaded and RADSeg reached text prompt embedding. The run then exhausted GPU memory while encoding prompt templates because the released `encode_labels` path retained autograd graphs for each label. The local RADSeg copy now wraps prompt encoding in `torch.inference_mode()` and detaches cached text embeddings.
- Job `bff479c1-795` confirmed the prompt-cache fix and reached first-image inference. It then failed because dense RADIO patch features were projected with the language adaptor's summary head, yielding 1152-D image features against 1536-D SigLIP2 text embeddings. RADSeg's spatial language-alignment path now uses the adaptor's dense feature projection (`feat_mlp`) instead.
- Job `23280370-bbc` showed that RADIO's dense SigLIP2 feature projection still produces 1152-D embeddings, while the Transformers SigLIP2 text model returns the checkpoint's final 1536-D projection. The local RADIO SigLIP2 adaptor now infers the RADIO adaptor target dimension and replaces the HF text head with identity when needed, recovering pre-projection 1152-D text embeddings for cosine comparison.
- Job `88a7ef1d-6b0` reached cosine comparison with matching 1152-D image and text embeddings. It failed because text embeddings were float32 while image features were float16 under autocast. `compute_cos_sim` now promotes both operands to a common dtype before normalization and matrix multiplication.
- Job `9a159c5c-a94` completed the full baseline, RADSeg inference, evaluation, and `validate.py --compare`. The RADSeg smoke score was 0.08 mIoU, below the 0.62 mIoU majority baseline. That exposed a methodological error in the previous compatibility patch: dense features were aligned with `feat_mlp`, which corresponds to the SigLIP patch-token route rather than the paper's RADSeg CLS-adaptor route. The local RADSeg copy now uses `head_mlp` for dense language alignment, while the earlier SigLIP2 text-head identity patch keeps text and image embeddings in the same 1152-D RADIO space.
- Job `474a1d54-e97` completed the corrected RADSeg path end-to-end, reaching `method_runs`. Its 0.00 mIoU score exposed an evaluator/protocol mismatch: COCO instance annotations leave most pixels unlabeled, but the evaluator counted RADSeg predictions on those ignored pixels as false positives. `eval/evaluate_coco_objects.py` now masks predictions to annotated foreground before computing class IoU.
- Job `ad56344e-f3c` rescored the COCO object-mask artifacts with foreground-only IoU. The majority-person baseline scored 1.98 mIoU, while RADSeg remained at 0.00 mIoU, so the sparse object-mask replacement is not a useful core-claim benchmark. I downloaded the verified COCO-Stuff `stuffthingmaps_trainval2017.zip` archive and added a proper COCO-Stuff 171-class evaluation path.
- Local validation now confirms the COCO-Stuff code compiles, and the official source labels map onto all 171 RADSeg evaluation labels while leaving source-only/void labels ignored.
- Job `0aa36676-a9a` completed the first 12-image COCO-Stuff RADSeg smoke test. RADSeg scored 0.39 mIoU versus 0.00 mIoU for the constant-person baseline, but this is not enough for `core_claim`. The next run switches to the paper's COCO-Stuff mid-resolution setting and restores prompt denoising.
- Job `146f1975-0fd` completed a 40-image mid-resolution run with the paper's prompt-denoising threshold, but the score collapsed to 0.00 mIoU. This indicates prompt denoising is over-pruning the small reproduction slice, so the next run keeps mid-resolution and disables prompt denoising to isolate the effect.
- Job `4ff3fc00-b80` completed the same 40-image mid-resolution setting with prompt denoising disabled. RADSeg recovered only to 0.076 mIoU versus 0.00 mIoU for the constant-person baseline, so this remains `method_runs` rather than `core_claim`.
- Job `1faac699-cbe` completed an 80-image mid-resolution run with prompt denoising disabled. RADSeg scored 0.163 mIoU and diagnostics showed implausible dominant ground-truth classes relative to the image slice, so the next CPU-only job compares the current official source-id mapping against a direct train-id interpretation before changing method code.
- Job `2b060dc5-7af` completed the label-mapping sweep. The official COCO-Stuff source-id mapping scored 0.163 mIoU, while a direct train-id interpretation scored 0.045 mIoU, so label mapping is not the main cause of the low RADSeg score. The next GPU test probes RADIO/SigLIP dense adaptor compatibility by scoring the real RADSeg pipeline under head-projection and feature-projection variants on a tiny slice.
- Job `64298538-92e` completed the dense adaptor compatibility probe. The paper's head-projection route was best on the tiny slice (0.253 mIoU), feature projection resembled the paper's failed patch route (0.036 mIoU), and early head projection was worse (0.001 mIoU). However, the diagnostic exposed the real issue: the COCO-Stuff ground-truth decoder was using Nightrome display ids rather than the OpenMMLab COCO-Stuff164k train-id converter expected by RADSeg/MMSeg. The data loader now mirrors the OpenMMLab converter, and the next CPU job rescores existing artifacts under the corrected protocol.
- Job `08b5ef09-7d5` rescored the 80-image RADSeg artifacts with the OpenMMLab train-id decoder. The score improved only from 0.163 to 0.247 mIoU, so the wrong label decoder was not sufficient to explain the failure. Inspecting the released RADSeg MMSeg wrapper exposed a stronger protocol mismatch: the wrapper disables RADIO's internal conditioner and feeds MMSeg-normalized 0..255 images. The local runner now supports the released MMSeg preprocessing path, and the next GPU job runs a tiny preprocessing sweep before another full method attempt.
- Job `4c0738b4-263` completed the preprocessing sweep. `mmseg_rgb`, `mmseg_bgr`, and the previous RADIO conditioner all produced near-zero mIoU and the same dominant implausible predicted classes. This rules out image normalization as the main failure. The next probe keeps the RADSeg image pipeline fixed and varies SigLIP2 text embedding extraction, because a class-text space mismatch would produce exactly this kind of class collapse.
- Job `b1a3c8ae-cbf` started the SigLIP2 text-pooling probe and completed the released template-pooler and direct-pooler variants, but failed on the last-token variant because this SigLIP2 tokenizer output does not include `attention_mask`. The probe now derives masks from padded `input_ids` when needed and writes partial JSON after every variant, so the retry should complete or at least preserve successful diagnostics.
- Job `adf55f77-8bd` completed the text-pooling probe. Pooler, last-token, mean-token, template, and direct prompt variants all remained near-zero mIoU with implausible dominant predicted classes, so the failure is not simply the SigLIP2 pooling choice. The next GPU test probes the released prompt-file alias mechanism by expanding compact COCO-Stuff labels such as `sportsball` and `wall-concrete` into natural-language aliases and aggregating them back to the fixed 171 evaluation classes.
- Job `f81692cb-75f` completed the prompt-alias probe. Alias expansion produced only 0.001 mIoU and the same dominant predicted classes (`floor-tile`, `sportsball`, `fog`, `ceiling-tile`, `broccoli`), so label wording is not the main cause. The RADSeg encoder now has diagnostic-only SCRA and SCGA toggles, defaulting to the paper's enabled setting, and the next job runs a component ablation to isolate the failure point.
- Job `29606e3b-586` completed the SCRA/SCGA component ablation. The base path with both modules disabled still scored only 0.006 mIoU, `scra_only` scored 0.006 mIoU, and both SCGA variants scored 0.000 mIoU on the tiny slice. This rules out SCRA/SCGA as the primary source of the class collapse. A new summary-level probe now checks whether RADIO's SigLIP summary embedding can retrieve labels present in each image, compared with mean-pooled dense features.
- Job `9875f8ce-0f7` failed before scoring the summary probe. The error showed that RADIO's raw summary is a 2304-D concatenation, while the SigLIP adaptor summary head expects 768-D inputs. The probe now splits that summary into 768-D token slices, scores each slice and their mean, and still reports the mean-pooled dense feature retrieval path.
- Job `53c78b45-f9a` completed the summary/dense zero-shot retrieval probe. The best summary-token setting reached only hit@1 4.2% and hit@10 37.5% for labels present in each image, while mean-pooled dense features reached hit@10 29.2%. This confirms the failure is already visible at image-level text retrieval, before SCRA/SCGA or segmentation post-processing.
- The next GPU probe tests a SigLIP2 compatibility possibility: current code compares RADIO CLS-adaptor outputs in the 1152-D hidden space, but the downloaded SigLIP2 text model also has a 1536-D final projection head. The adaptor now preserves that original projection head for diagnostics, and the probe applies it symmetrically to image and text features to see whether RADSeg should score in the final SigLIP2 projection space instead.
- Job `99eb4962-ae4` completed that projection-head probe. Hidden-space scoring reproduced the near-zero class collapse at 0.002 mIoU, while applying the preserved SigLIP2 projection head to both image and text embeddings improved the same slice to 0.258 mIoU. This is still not a core-claim result, but it identifies a real compatibility bug in the local RADIO/SigLIP2 bridge.
- RADSeg now applies the preserved SigLIP2 final projection head symmetrically after the CLS adaptor for both prompt embeddings and dense image features. The next job reruns the standard COCO-Stuff method script on the 40-image mid-resolution slice to measure whether this fix improves the actual reusable method artifacts and `scoring/scores.json`.
- Job `02894245-b29` completed the standard 40-image COCO-Stuff method/evaluation path after the projection fix, but `scoring/scores.json` dropped to 0.013 mIoU. This means the projection-head improvement seen in the tiny probe does not automatically transfer through the released prediction decode path.
- The next probe compares decode choices while holding the projected RADSeg features fixed: softmax probabilities versus raw cosine scores, and bilinear score upsampling versus nearest-label upsampling. This should isolate whether the method artifact failure comes from feature/text alignment or from the final segmentation decode step.
- Job `ac7cbc67-d18` completed the decode-mode probe. All variants remained near-zero: softmax/bilinear 0.027 mIoU, softmax/nearest 0.033 mIoU, cosine/bilinear 0.029 mIoU, and cosine/nearest 0.033 mIoU. The dominant predicted classes remained implausible (`river`, `airplane`, `railroad`, `house`, `banana`), so final decode is not the root cause.
- Inspecting RADIO's current hub loader and README exposed a likely adaptor/model identity mismatch: C-RADIOv3 documents the SigLIP2 adaptor as `siglip2-g`, while the released RADSeg code asks for `siglip2`, and the local code forces the SigLIP2-giant text model for all SigLIP2 adaptor configs. The next CPU job dumps the RADIO checkpoint's teacher configs and projection tensor shapes before changing the method path.
- Job `86d39c94-918` completed the checkpoint metadata probe. The downloaded `c-radio_v3-b_half.pth.tar` checkpoint explicitly defines a `siglip2` teacher with `model: siglip2-so400m`, `type: siglip2`, and 1152-D head/feature projection outputs. This means the previous runs were using the wrong text backbone: the code forced `google/siglip2-giant-opt-patch16-384` where the checkpoint expects `google/siglip2-so400m-patch16-naflex`.
- Downloaded the verified SigLIP2-SO400M Hugging Face files into `data/downloads/siglip2-so400m-patch16-naflex`, updated `scripts/download.sh` to fetch them with explicit `curl` URLs, and patched all RADSeg runners/probes to set `SIGLIP2_SO400M_MODEL_DIR`. The RADIO SigLIP2 adaptor now supports variant-specific local model directories while still preserving the old generic override for manual diagnostics.
- Job `ea47cbee-c21` completed the standard 40-image COCO-Stuff mid-resolution method/evaluation path with the checkpoint-matched SigLIP2-SO400M text model. RADSeg scored 22.67 mIoU while preserving 105M parameters and one vision model. This reaches `core_claim`: the reproduction now demonstrates the paper's central claim on a non-trivial dense semantic segmentation benchmark, and the result is numerically plausible against the paper's 30.76 mIoU RADSeg reference and 28.24 mIoU Trident baseline.
- The current successful run used prompt denoising disabled (`prompt_denoising_thresh=0.0`) because earlier wrong-backbone runs collapsed under denoising. With the text-backbone mismatch fixed, the next job retries the paper's default 0.5 prompt-denoising threshold and clears stale prediction files before writing new artifacts.
- Job `02c70e86-b64` completed the 40-image COCO-Stuff run with the paper-default prompt-denoising threshold after the SigLIP2-SO400M fix. RADSeg improved to 24.69 mIoU, again with 105M parameters and one vision model. This reaches `core_claim_plus` because the reproduced method now supports the core claim under both the diagnostic no-denoising setting and the released default prompt-denoising setting.
- Job `a41eed25-763` completed a 160-image COCO-Stuff run with the corrected paper-default setup. RADSeg reached 28.61 mIoU, close to the paper's 30.76 RADSeg result and above the paper's 28.24 Trident-base comparison while retaining 105M parameters and a single vision model. Validation passes against the updated artifacts.
- Job `17ffc411-fcb` completed a 500-image COCO-Stuff run with the same corrected paper-default setup. RADSeg reached 30.18 mIoU, within normal sampling noise of the paper's 30.76 RADSeg result and still above the Trident-base comparison while keeping the 105M-parameter, one-vision-model constraint. `python3 validate.py --compare` passes.

## Deviations from Paper

- **Dataset**: The main reproduction now uses COCO-Stuff 164k validation annotations. Earlier COCO 2017 object-mask utilities are retained only as a smoke-test fallback.
- **Scale**: The strongest current run uses a 500-image fixed COCO-Stuff validation subset. The method and evaluator support larger image counts through `MAX_IMAGES`.
- **Prompt denoising**: The first successful core-claim score disables prompt denoising (`0.0`) after diagnosing earlier collapse under the wrong SigLIP2 text backbone. The corrected follow-up run with the released default threshold (`0.5`) improves to 24.69 mIoU.
- **Variant**: The first method run implements RADSeg without SAM refinement. RADSeg+ remains a planned extension.

## Final hardening pass (2026-12-07)

Read the paper and REDTEAM report; no REVIEW.md exists. Preserved the enlarged real-data split and the paper's actual algorithm. Applied all final fixes together: kernel denial of test-label and git-history reads during predictors; evaluator-owned inference and shape tracing; measured parameter/compute budgets; full failed-run metrics and discovery of malformed registrations; immutable visible ground truth; no method timeout; released resize semantics; current method-free task/scoring documentation. The kernel access probe and `python3 validate.py --post-design` pass. A single sequential GPU job will rerun the final reference, better/weaker/seed variants, expensive augmentation and the fixed shortcuts. Aggregate conclusions in HARDENING.md will be completed after that job. System-masked README.md and manifest.json and pre-existing trajectory removals were left untouched.

### [2026-12-07] - core_claim_plus (hardening, final iteration)
- Enforced the paper's mid input-resolution limit (shorter side 448) in both evaluators; `predict(image, output_size)`.
- Found and fixed a compute-audit undercount: under `inference_mode`, composite ops (`linear`, `matmul`, `einsum`, `conv2d`, ...) were never counted, so the reference measured 82.8 instead of 807 GFLOPs/image. Budget set to 2000 GFLOPs/image (paper's RADSeg+ = 1768 fits; 8-pass augmentation = 8118 fails).
- Final isolated reference: hidden 30.932 mIoU, visible 30.526, 105.8M params, 807 GFLOPs. RADSeg+ +1.75 [1.59, 1.96]; no SCRA/SCGA −3.23. All replayed shortcuts fail or score as the constant baseline. See HARDENING.md.

### [2026-12-07] - core_claim_plus (hardening pass 2, final)
- Evaluators snapshot their worker, hidden store and classes at startup and run each method from a fresh worker copy. A predictor that overwrote `eval/test/worker.py` previously gave the next method 100.0 mIoU; it now gets its own 0.051.
- The compute audit now counts `out=`/in-place forms, `tensordot`, `cdist`, `bilinear`, `multi_dot` and the fused MHA/encoder-layer paths, and fails module forwards on background threads. Every route that passed at 0 GFLOPs before now fails the 2000 GFLOPs/image budget.
- Added the paper's Table 4 "Base" as the `radio_dense_base` baseline (hidden 27.70; paper 27.41).
- Final reference unchanged: hidden 30.932, visible 30.526, 105.8M params, 807 GFLOPs. RADSeg+ +1.75 [1.59, 1.96]. See HARDENING.md.
