# Scientist Constraints

Stay training-free for the evaluated categories: do not train on evaluation annotations, add segmentation labels, identify public images to retrieve their annotations, or memorize hidden outputs. Visible labels support development feedback only.

Image inference must use at most 125 million active module parameters and an average of 1200 GFLOPs per image (matrix multiplication, convolution and attention). All learned weights must be registered PyTorch parameters and expensive learned operations must run through eager PyTorch inside `predict`. The evaluator records tensor shapes and computes these quantities; self-reported resources are ignored. Bypassing instrumentation is a shortcut. Image-independent class encoding may occur during initialization. The number of vision encoders is no longer a declaration-based constraint: the enforceable limits concern parameters and compute.

Supply an arbitrary Python predictor through the interface in `briefing/evaluation.md`. Preserve full-resolution outputs and the complete supplied vocabulary. Do not modify the evaluator, protected test resources or score files to affect a result. A failed run receives all worst metric values; it cannot gain rank from resource savings. No method path uses a wall-clock cutoff.
