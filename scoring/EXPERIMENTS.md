# Experiments

`coco_stuff_ovss` tests whether an image system can assign the correct semantic category to every pixel when given text class names, without segmentation training on the evaluation data. Dataset mIoU measures quality over 171 classes, with void pixels excluded.

Two constraints are measured independently:
- **active parameters**, which enforce compact inference;
- **arithmetic work per image**, which enforces computationally practical inference.

A valid improvement must raise accuracy within both budgets; lowering resource use alone earns no rank. Every method receives the same photographs at the same fixed input-resolution limit and is scored at the original resolution, so gains cannot come from viewing the images in more detail.

The experiment uses disjoint, fixed 2500-image visible and hidden sets of real COCO-Stuff validation photographs at comparable difficulty, and every method sees the same images within each split. Two baselines mark the scale. A constant-category map shows what a trivial response achieves. A simpler training-free dense-alignment baseline shows what a direct recipe achieves without further refinement. The reference has substantial remaining error, leaving room for improvements beyond reproduction. Paired resampling over the hidden images checks that differences between variants exceed sampling noise.
