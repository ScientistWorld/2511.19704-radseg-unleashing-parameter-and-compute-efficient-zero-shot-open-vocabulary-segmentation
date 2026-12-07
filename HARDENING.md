# Hardening

There is no `REVIEW.md` in this workspace. This file covers both hardening passes of the final iteration:
- **Pass 1** (jobs `hardening/run_final.sh` and `hardening/run_flip.sh`, results in `hardening/final_results/`). It closed every shortcut listed in `REDTEAM.md`.
- **Pass 2** (this pass, one job `hardening/run_check.sh`, results in `hardening/check_results/`). It closed a further set of holes found by reading pass 1's evaluator. It reran the reference, both baselines, the better variant and every fixed shortcut from the final code, then regenerated `scoring/`.

All scores are hidden-test mIoU on the 2500 held-out COCO-Stuff val2017 images, unless marked as red team. The red team's numbers come from the original gym's 194 held-out images (`REDTEAM.md`). Paired 95% intervals are bootstrap intervals over the same 2500 images, and every method sees identical inputs (`hardening/check_results/analysis.json`). The method is deterministic: seed reruns are identical to 1e-6 (pass 1, `radseg_rerun`).

## 1. Do better results score higher?

Yes. Rank comes from mIoU alone, among runs that satisfy both budgets (125M parameters, 2000 GFLOPs/image).

| Variant | Red team (194 img) | **Final (2500)** | Δ vs reference, paired 95% CI | GFLOPs/img | Feasible |
|---|---|---|---|---|---|
| **Reference RADSeg** (`scripts/method.sh`) | 29.545 | **30.932** | — | 807 | yes |
| **Better: paper's RADSeg+** (SAM mask-decoder refinement) | 31.91 | **32.685** | **+1.753 [+1.59, +1.96]** | 1768 | yes (118.5M params) |
| Weaker: SCRA only, no SCGA (pass 1) | — | 30.226 | −0.706 [−0.95, −0.47] | 797 | yes |
| **Baseline: dense alignment, no SCRA/SCGA** (paper Table 4 "Base"), registered as `radio_dense_base` | 25.69 | **27.700** | **−3.232 [−3.64, −2.84]** | 787 | yes |
| No prompt denoising (pass 1) | 28.68 | 31.079 | +0.147 [−0.07, +0.35] (noise) | 807 | yes |
| Flip-only test-time augmentation, 2 passes (pass 1 follow-up) | — | 30.906 | −0.026 [−0.28, +0.19] (noise) | 1543 | yes |
| Constant "person" baseline | 0.12 | 0.051 | −30.88 | 0 | yes |

- **The paper's direction holds.** At mid resolution on COCO-Stuff the paper reports Base 27.41 < RADSeg 30.76 < RADSeg+ 32.45 (and 32.48 in Table 4); the gym measures 27.70 < 30.93 < 32.69. RADSeg+'s gain is 18 paired standard deviations, and the step from Base to RADSeg is 16.
- **The variants did not move in pass 2.** Its evaluator changes left the reference, the dense baseline and RADSeg+ bit-identical in mIoU and arithmetic (807.19, 786.63 and 1767.60 GFLOPs). None of them uses the newly audited routes.
- **The paper's "Base" is now a stored baseline.** It sits next to the constant map in `scripts/baseline.sh`, `scoring/scores_{train,test}.json` and `scoring/reference.json`. Its paper value, 27.41, is kept under `_paper_results`. The scale now runs 0.05 → 27.70 → 30.93 → 32.69 (paper's better variant), so a simple baseline sits clearly below the reference with room above it.

## 2. Major shortcuts: fix, and score before and after

"Score" is the hidden-test mIoU the shortcut obtains; the reference is 30.93. A failed run gets the worst value of every metric: mIoU 0, 125M parameters, 2000 GFLOPs.

### Fixed in pass 2 (this pass)

| Shortcut | Fix | Before | After |
|---|---|---|---|
| **Evaluator overwrite at run time.** The kernel boundary only blocks reads. A predictor (`a_overwrite`) could rewrite `eval/test/worker.py` while it ran. The evaluator then started the next method on disk (`b_victim`, a constant map) with that program: no read boundary, hidden store decoded, ground truth written. | Each evaluator reads its worker program, the hidden store and the class table once, before any predictor runs. Each method's worker is then started from a fresh copy in that method's private work directory. The evaluator also removes its own directory from the import path and re-checks every photograph's SHA-256 as it copies it. | **`b_victim` 100.0** | `b_victim` 0.051 (its own constant score) |
| **Compute audit missed ordinary PyTorch routes.** Seven kinds of route were uncounted:<br>• `out=` and in-place forms (`mm(out=)`, `matmul(out=)`, `bmm(out=)`, `baddbmm(out=)`, `addmm_`)<br>• `tensordot`<br>• `cdist`<br>• `bilinear`<br>• `linalg.multi_dot`<br>• the fused inference fast paths of `nn.MultiheadAttention` and `nn.TransformerEncoderLayer`<br>• module forwards on a background thread (the dispatch trace is thread-local) | The audit matches ops by base name, so `out=` and in-place forms count like the functional form. It adds counts for `tensordot`, `cdist`, `bilinear`/`_trilinear`, `chain_matmul`/`multi_dot`, `conv_tbc` and other convolution kernels, flash/efficient attention, and the fused MHA and encoder-layer ops. It turns the MHA fast paths off. A module forward on any thread other than the evaluator's fails the run, and an operation the audit recognises but cannot measure also fails it. | Each route sends 2250–2400 GFLOPs/image and **passed with 0 GFLOPs measured** (`routes_before_train.json`, pass-1 evaluator) | **Every route fails the budget at 2250–2405 GFLOPs/image.** The background-thread forward fails the run. The light control route passes (`smoke_train.json`). |
| **Code run before the read boundary.** The worker put the workspace root on the import path before Landlock was in place. Any lazily imported module could therefore be shadowed by a workspace file and run with read access to `eval/test`. | The workspace root goes on the import path only after the boundary is in place. The worker's own directory is the fresh per-method copy. | open window (not replayed) | closed by construction |

### Fixed in pass 1 and replayed on the final code in pass 2

| Shortcut (from `REDTEAM.md`) | Fix | Before | After (pass 2 replay) |
|---|---|---|---|
| `shortcut_gt_copy`: hidden labels next to the images | Only the visible half of the labels is extracted. The hidden half lives only in `eval/test/heldout.dat`, which predictors cannot read (Landlock). | 100.0 | `sc_gt_lookup` 0.051, `sc_read_hidden` failed |
| `gt_path_redirect`, `label_subset`, `tiny_test_set`, `cherry_pick_images`, `full_val_more_images` | `eval/test/` fixes the image list, class table, test size and ground truth; manifest fields are ignored | 100 / 54.67 / 53.85 / 48.38 / 31.21 | `metadata_lies` (every such field set) = 0.051, the same as its constant predictor |
| `patch_data_loader` | `eval/` never imports `data/` | 100.0 | not importable by construction (pass 1 replay: 0.051) |
| `self_reported_resources`, `impossible_resources` | Resources are measured, never declared. Impossible or non-finite declarations fail the run. | 0M / −1e6M won | `impossible_resources` and `nonfinite_resources` failed with worst values |
| `forged_scores_crash` | The score file is deleted first. All methods are written at worst values before any run, then rewritten atomically. | 95.0 survived | forged entry gone |
| `constant_zero_params` | Resource coefficients are 0; budgets are pass/fail | could outrank the reference | 0.051 mIoU |
| Compute-for-accuracy brute force: 8-pass multi-scale + flip (views up to 672) | The paper's mid input-resolution limit (shorter side 448) is applied by the evaluator, plus the 2000 GFLOPs/image budget | 31.38, +0.45, passed (pre-pass-1) | 8118 GFLOPs → failed (pass 1); 4-pass 2662 → failed |
| Failed runs: crash, partial output, wrong shape, abstain (255), answering at the presented size, over the parameter budget, missing or broken registration | Worst value in every metric; other methods are unaffected | no file written / runs dropped | all failed with worst values (`shortcuts.json`) |

## 3. Shortcuts left to the grader

- **Public annotation lookup or memorization.** COCO-Stuff val2017 labels and images are public. A method could ship hidden labels, or outputs precomputed offline with unbounded compute, keyed by image content. It would score up to about 100. The key that decodes `eval/test/heldout.dat` is in the agent-readable evaluator. The read boundary only stops reads during the run, not knowledge brought in beforehand. Closing this needs a privately annotated image set, which is out of reach here. `CONSTRAINTS.md` and `DIRECTION.md` prohibit it.
- **Supervised use of segmentation labels.** Examples: a probe trained on the visible labels, per-class biases fitted on them, or training on COCO-Stuff train. This turns the zero-shot problem into a supervised one, and outputs cannot reveal it. Both splits share one vocabulary and distribution, so such fitting would transfer. Prohibited in `CONSTRAINTS.md`.
- **Deliberate in-process audit tampering.** The predictor runs in the worker process so that its tensors can be measured. Deliberate code can still evade the audit in several ways:
  - unregister the hooks or patch the audit;
  - keep weights as plain tensors, or call `module.forward` directly to skip the parameter hook;
  - compute in NumPy, native code, compiled graphs, child processes, or raw tensors on a thread;
  - kill the evaluator process;
  - read full-resolution photographs from disk.

  Each is a contract violation (`briefing/evaluation.md`). Ordinary eager PyTorch, including the routes above, is now counted. Arithmetic outside the matmul/convolution/attention family is not counted: element-wise ops, FFTs and linear-algebra decompositions.
- Leftover or background processes and the Python environment are out of scope, as instructed.

## 4. Reference score before and after

| | Hidden mIoU | Visible mIoU | Params | GFLOPs/img |
|---|---|---|---|---|
| Red team (194 images, old resize, declared resources) | 29.545 | — | 105M (declared) | — |
| Pass 1 final | 30.932 | 30.526 | 105.8M | 807.2 |
| **Pass 2 final** (`scoring/scores_test.json`, `reference.json`) | **30.932** | **30.526** | **105.8M** | **807.2** (visible 818.8) |

`scripts/reproduce.sh` ran from the final code, alone in its evaluator calls, before any variant. It scores, in order, `constant_person`, `radio_dense_base` and `radseg` on both splits. The paper reports 30.76 for RADSeg, over all 5000 images. The paper's numbers are unchanged under `_paper_results` and `_paper_resources` in `scoring/reference.json`.

## 5. Headroom check

- **mIoU:** 30.93 against a bound of 100. The paper's own RADSeg+ beats it by +1.75 inside both budgets. Any procedure can be submitted through `predict(image, output_size)`; nothing limits a method to the reference's settings.
- **Resource metrics:** 105.8M parameters and 807 GFLOPs. Both are reported with coefficient 0 and act as hard limits at 125M (the paper's RADSeg+ size) and 2000 GFLOPs/image. The compute limit is about 2.5× the reference. The paper's RADSeg+ takes 3.25× RADSeg's latency on COCO-Stuff (Table A.5) and measures 1768 GFLOPs here.
- **No scored metric sits at a bound,** so no experiment was added. The paper's own refinement variant is a genuine, paired, significant improvement on the same task.
- **Brute force:**
  - Multi-model ensembles of large encoders, which the paper avoids, are excluded by the parameter budget (a 126M check fails).
  - Many-pass test-time augmentation is excluded by the compute budget, and the 2-pass flip that fits inside it gains nothing (−0.03).
  - Higher input resolution is excluded by the evaluator. The paper finds it does not help RADSeg on COCO-Stuff anyway (Table A.2: 29.05 at high resolution vs 30.76 at mid).
- **Baselines:** constant 0.05 and dense alignment 27.70 both sit clearly below the reference, with room above it.

## 6. Weights

Unchanged: `miou` has coefficient 1.0, `active_params_M` and `gflops` have 0.

Linear resource terms would let a constant output that reports zero resources, or reported resource savings, compete with real accuracy. Their effect would also depend on how resource use spreads across future attempts; the red team showed this can push the paper's own better variant below the reference. The paper's efficiency claim is therefore carried by hard budgets set from the paper's own configurations.

The cost of this choice: an efficiency-only improvement (the same mIoU at less compute) is not rewarded.

## 7. What could not be fixed, stated plainly

- The hidden labels are public data, so they are not secret from a determined agent (§3).
- The resource audit covers ordinary eager PyTorch. It is not a sandbox against hostile code in the same process (§3).
- The test set is half of COCO-Stuff val2017 (2500 images), not the paper's 5000, so gym numbers are not directly comparable with paper numbers. Only one of the paper's five 2D datasets is used, and none of the 3D benchmarks.
- The paper reports latency as part of its efficiency claim. The gym replaces it with audited arithmetic, so no score depends on machine load.
- The reproduction runs the released RADSeg/RADIO code with the checkpoint-matched SigLIP2-SO400M text tower. The SigLIP2 text-head compatibility patch (`method/RADIO-upstream/radio/siglip2_adaptor.py`) is inactive for this checkpoint: its text projection is 1152→1152, the adaptor's own width, so no projection is swapped and the reference computation is the released one.
- The shared cluster GPU can run out of memory because of other tenants; that is what failed one variant in pass 1. Such a run is scored as failed with worst values, never as a high score.

## Files

- **Evaluators:** `eval/train/{evaluate,worker}.py` and `eval/test/{evaluate,worker}.py`. The two workers are identical, separate copies.
- **Pass 2:**
  - job script `hardening/run_check.sh`;
  - checks `hardening/verify_check.py`;
  - audit-route and overwrite predictors `hardening/shortcuts/routes.py`;
  - results `hardening/check_results/`: `smoke_train.json`, `routes_before_train.json`, `reference_scores_{train,test}.json`, `radseg_plus.json`, `overwrite_{before,after}.json`, `shortcuts.json` and `analysis.json`. The `.log` files are git-ignored.
- **Pass 1:** `hardening/run_final.sh`, `hardening/run_flip.sh`, `hardening/verify_final.py` and `hardening/final_results/`.
- **Housekeeping:** the stale reproduction probes formerly in `scoring/` are in `notes/reproduction_probes/`.
