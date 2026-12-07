# Scientist Constraints

Stay training-free for the evaluated categories. Do not train on evaluation annotations or any other segmentation labels, identify public images to retrieve their annotations, or memorize hidden outputs. Visible labels support development feedback only.

Image inference must use at most 125 million active module parameters and an average of at most 2000 GFLOPs per image (matrix multiplication, convolution and attention). All learned weights must be registered PyTorch parameters, and expensive learned operations must run through eager PyTorch inside `predict`, on the calling thread. The evaluator records tensor shapes and computes these quantities; self-reported resources are ignored. Bypassing the instrumentation is a shortcut. Image-independent class encoding may occur during initialization.

Methods receive each photograph at the benchmark's input-resolution limit (shorter side 448, aspect ratio kept). Reading evaluation photographs at higher resolution by any other route is a shortcut. Resampling the supplied image internally is allowed within the compute budget.

Supply an arbitrary Python predictor through the interface in `briefing/evaluation.md`. Return labels at the supplied `output_size` (the original resolution) over the complete supplied vocabulary. Do not modify the evaluator, its worker, protected test resources or score files to affect a result, before or during a run. A failed run receives all worst metric values and cannot gain rank from resource savings. No method path uses a wall-clock cutoff.
