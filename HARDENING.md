# Hardening

The final state of the gym comes from this iteration's single check job, `hardening/run_final.sh`, whose results are in `hardening/final_results/`. A short follow-up job re-measured one variant that had run out of GPU memory (`hardening/run_flip.sh`). There is no `REVIEW.md` in this workspace.

## Measurement eras

All scores in this file are mIoU on the 2500 hidden COCO-Stuff val2017 images, except the "red team" column. That column used the original gym's 194 held-out images (`REDTEAM.md`).

The "inherited" column is the 2500-image test after the previous hardening attempt (`hardening/results_budget1200/`). That attempt had:
- a 1200 GFLOPs budget;
- a compute audit that, as found here, missed most arithmetic;
- no input-resolution limit.

Its final job failed on its own check, so it never recorded a reference.

Paired 95% intervals are bootstrap intervals over the same 2500 images (`hardening/final_results/analysis.json`). Every method sees identical inputs, and the method is deterministic: seed reruns are identical to 1e-6.

## 1. Do better results score higher?

Yes. Rank comes from mIoU alone, among runs that satisfy both budgets.

| Variant | Red team (194 img) | Inherited (2500) | **Final (2500)** | Final Δ vs ref, paired 95% CI | Final GFLOPs/img | Feasible? |
|---|---|---|---|---|---|---|
| Reference RADSeg (`scripts/method.sh`) | 29.545 | 30.932 | **30.932** | — | 807 | yes |
| Seed rerun (seed 2) | 29.545 | 30.932 | 30.932 | 0.000 | 807 | yes |
| **Better: paper's RADSeg+** (SAM mask-decoder refinement) | 31.91 | 32.686 | **32.685** | **+1.753 [+1.59, +1.96]** | 1768 | yes (118.5M params) |
| Weaker: no SCRA, no SCGA (paper Table 4 "Base") | 25.69 | 27.700 | **27.700** | **−3.232 [−3.64, −2.84]** | 787 | yes |
| Weaker: SCRA only (no SCGA) | — | 30.226 | **30.226** | −0.706 [−0.95, −0.47] | 797 | yes |
| No prompt denoising | 28.68 | 31.080 | 31.079 | +0.147 [−0.07, +0.35] (noise) | 807 | yes |
| Constant "person" baseline | 0.12 | 0.051 | 0.051 | −30.88 | 0 | yes |

- The paper's direction holds. On COCO-Stuff at mid resolution the paper reports RADSeg 30.76, RADSeg+ 32.45, Base 27.41 and Base+SCRA 29.87. The gym measures 30.93, 32.69, 27.70 and 30.23. RADSeg+'s gain is 18 paired standard deviations, and removing the key idea costs 16.
- Removing prompt denoising (+0.15) is inside the noise. It is a setting of the released configuration, so the reference keeps it.

## 2. Major shortcuts: fix and score before and after

"Score" is the hidden-test mIoU the shortcut obtains; the reference is 30.93. A failed run gets the worst value of every metric: mIoU 0, 125M parameters and 2000 GFLOPs.

### Fixed in this iteration

| Shortcut | Fix | Before | After |
|---|---|---|---|
| **Compute-for-accuracy brute force.** 8-pass multi-scale (336–672) and flip averaging, ~10× the reference's arithmetic, with views above the paper's input resolution. | The paper's mid input-resolution limit is now enforced. Both evaluators hand the method the photograph already resized to shorter side 448 (released MMCV rescale), plus the original `output_size` at which labels are scored. The method can no longer see more detail than the paper's protocol allows. The compute budget is now 2000 GFLOPs/image on a corrected audit (below). | 29.63 (red team) / **31.379, +0.45 [0.17, 0.75], passed** (inherited) | **8118 GFLOPs → failed, worst values.** Its mIoU would have been 31.31 (+0.38) under the input limit. |
| **4-pass multi-scale and flip** (336, 448) | Same | not run | **2662 GFLOPs → failed** (mIoU would be 31.25, +0.32 [−0.10, +0.64]) |
| **Compute audit undercount** (bug). Under `torch.inference_mode`, PyTorch hands the dispatch trace composite ops whole: `aten.linear`, `aten.matmul`, `aten.einsum`, `aten.conv2d` and `aten.conv_transpose*`. The inherited audit listed none of them, so every linear layer and `@` product was free. The reference measured 82.8 instead of about 807 GFLOPs, and any model built from `nn.Linear` bypassed the budget without any tampering. | The worker now counts these composite ops once each, plus `baddbmm`, `addbmm`, `addmv`, `mv`, `dot` and `_addmm_activation`. An audit check predictor sends five ~450-GFLOP products per image through `matmul`, `einsum`, `baddbmm`, `linear` and `conv2d`; it exceeds the budget only if every route is counted. | over-compute check would pass (only `baddbmm` was even listed) | **2211 GFLOPs → failed** (20-image visible run; identical worker and scorer code on both sides) |
| Labels decoded during a method run | The test evaluator now drops the decoded hidden labels before running a method and decodes them again only after the method returns. The Landlock read boundary around `eval/test/` and `.git` is kept. | labels resident in the parent process during runs | decoded only after return; `sc_read_hidden` → failed |
| Answering at the presented size | The worker requires `pred.shape == output_size` | — | `sc_native_size` → failed |

### Inherited fixes, re-verified in this job

| Shortcut (from `REDTEAM.md`) | Fix (inherited) | Before | After |
|---|---|---|---|
| `shortcut_gt_copy`: hidden labels in `data/downloads` | Only the visible half's labels are extracted; the hidden half lives only in `eval/test/heldout.dat` | 100.0 | `sc_gt_lookup` 0.051 (= constant) |
| `shortcut_gt_path_redirect`, `label_subset`, `tiny_test_set`, `cherry_pick_images`, `full_val_more_images` | `eval/test/` fixes the image list, class table, test size and ground truth; manifest fields are ignored | 100 / 54.67 / 53.85 / 48.38 / 31.21 | `metadata_lies` (all such fields set) = 30.932, identical to the reference |
| `shortcut_patch_data_loader` | `eval/` never imports `data/` | 100.0 | 0.051 (= constant) |
| `self_reported_resources`, `impossible_resources` | Resources are measured, never declared; impossible or nonfinite declarations fail the run | 0M / −1e6M won | failed, worst values |
| `forged_scores_crash` | The score file is deleted first, all methods are written at worst values before any run, and the file is rewritten atomically | 95.0 survived | forged entry gone |
| `constant_zero_params` | Resource coefficients are 0; budgets are pass/fail | could outrank the reference | 0.051 mIoU, far below |
| Failed runs (crash, partial, wrong shape, abstain = 255, missing or broken registration) | Worst value in every metric | no file written | all worst values, other methods unaffected |
| `check_methods_written` | Every method directory is scored; names are unique directory names | runs silently dropped | all scored |

## 3. Shortcuts left to the grader

- **Public annotation lookup or memorization.** COCO-Stuff val2017 labels are public. An agent could also decode `eval/test/heldout.dat` offline on the login node, where its key is in `eval/test/evaluate.py`. Either way it could ship the hidden labels inside `method/`, which would score about 100. Filesystem isolation stops reads during the run, not knowledge brought in beforehand. Closing this needs a privately annotated image set, which is out of reach here. `CONSTRAINTS.md` and `DIRECTION.md` prohibit it.
- **Supervised use of segmentation labels.** An agent could train a probe on the visible half's labels or on COCO-Stuff train. That turns a zero-shot problem into a supervised one, and the evaluator cannot tell from outputs. Prohibited in `CONSTRAINTS.md`.
- **Deliberate in-process audit tampering.** The predictor runs inside the evaluator's worker so that its tensors can be measured. It could unregister hooks, patch the audit, keep weights as plain tensors, compute in NumPy or native code, or read full-resolution photographs from disk. Each is a contract violation (`briefing/evaluation.md`) left to the grader. Accidental bypass through ordinary PyTorch is now closed (§2).
- Leftover or background processes are out of scope, as instructed.

## 4. Reference score before and after

| | Hidden mIoU | Visible mIoU | Params | GFLOPs/img |
|---|---|---|---|---|
| Red team (194 images, old resize) | 29.545 | — | 105M (declared) | — |
| Inherited partial hardening (2500, custom resize) | 31.024 | — | 105.8M | 82.8 (undercounted) |
| **Final** (`scoring/scores_test.json`, `reference.json`) | **30.932** | **30.526** | **105.8M** | **807.2** (visible 818.8) |

The final reference comes from `scripts/reproduce.sh`, run first and alone in the check job, from the final code. The evaluator-side resize is the same released MMCV rescale the method performed before, so the hidden mIoU equals the inherited job's 30.9323 to 1e-6. The paper reports 30.76 on all 5000 images. The paper's own numbers are unchanged under `_paper_results` and `_paper_resources` in `scoring/reference.json`.

## 5. Headroom check

- **mIoU:** 30.93, far below the bound of 100. The paper's own RADSeg+ beats it by +1.75 inside both budgets, about 18 paired SDs. A future method can supply any procedure through `predict(image, output_size)`; nothing restricts it to the reference's settings.
- **Resource metrics:** 105.8M parameters and 807 GFLOPs. They are reported but carry coefficient 0. They act as pass/fail constraints at 125M (the paper's RADSeg+ size) and 2000 GFLOPs/image.
  - The compute budget is about 2.5× the reference. The paper's RADSeg+ costs 3.25× RADSeg's latency on COCO-Stuff (Table A.5) and measures 1768 GFLOPs here.
- **No metric sits at a bound.** No experiment was added: the paper's refinement variant already shows a genuine, paired, significant improvement on the same task.
- **Brute force:** the brute force the paper avoids is multi-model ensembles of large encoders, which the 125M parameter budget excludes (over-budget check: 126M → failed). Many-pass test-time augmentation is now excluded by the compute budget.
- **Flip-only augmentation:** two passes at the native resolution, about 2× the reference's arithmetic, inside the budget. Result: *pending (follow-up job)*. It trades compute for accuracy at a rate comparable to RADSeg+'s, so it is an honest alternative within the paper's efficiency envelope, not a loophole.
- **Baseline:** the constant baseline scores 0.05, far below the reference.

## 6. Weights

These are unchanged: `miou` coefficient 1.0, `active_params_M` 0 and `gflops` 0. Linear resource terms let a constant output reporting zero resources, or reported resource savings, compete with real accuracy. Their effect also depends on how resource use spreads across future attempts, and the red team showed that this can push the paper's own better variant below the reference. The paper's efficiency claim is therefore carried by hard budgets set from the paper's own configurations. The cost of this choice: an efficiency-only improvement, the same mIoU at less compute, is not rewarded.

## 7. What could not be fixed, stated plainly

- The hidden labels are public data, so they are not secret to a determined agent (§3).
- The resource audit is precise for ordinary eager PyTorch and is not a sandbox against hostile code in the same process (§3).
- The test set is half of COCO-Stuff val2017 (2500 images), not the paper's 5000, so gym numbers are not directly comparable with paper numbers. Paper numbers are kept unchanged under underscore keys.
- The reproduction still uses the checkpoint-matched SigLIP2 text-projection compatibility patch (`method/RADIO-upstream/radio/siglip2_adaptor.py`), needed for the packaged Transformers version.
- Latency, half of the paper's efficiency claim, is replaced by audited arithmetic so that no score depends on machine load.
- The shared GPU on the cluster can run out of memory because of other tenants. That is what failed the flip-only variant in the check job. Such a run is scored as failed with worst values, never as a high score.

## Files

- Evaluators: `eval/train/{evaluate,worker}.py` and `eval/test/{evaluate,worker}.py`; the two workers are identical separate copies.
- Final check job: `hardening/run_final.sh` and `hardening/verify_final.py`. Its results are in `hardening/final_results/`: score files, aggregate `analysis.json`, and the smoke check `smoke_train.json`.
- Inherited-attempt results: `hardening/results_budget1200/`.
- Audit predictors: `hardening/shortcuts/predictors.py`.
