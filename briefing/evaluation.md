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
