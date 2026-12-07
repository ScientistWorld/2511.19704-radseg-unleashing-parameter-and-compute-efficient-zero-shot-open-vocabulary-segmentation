# Experiments

`coco_stuff_ovss` tests whether an image system can assign correct semantic categories to every pixel when supplied with text class names, without segmentation training on the evaluation data. Dataset mIoU measures quality over 171 classes, with void pixels excluded. Independently measured active parameters and arithmetic work enforce compact, computationally practical inference. A valid improvement must increase accuracy within both budgets; lowering resource use alone does not earn rank.

The experiment uses disjoint, fixed 2500-image visible and hidden sets of real COCO-Stuff validation photographs at comparable difficulty. Every method sees the same images within each split. A constant-category baseline tests how much a trivial response achieves. The reference has substantial remaining error, allowing improvements beyond reproduction. Paired resampling over the hidden images checks that variant differences exceed sampling noise.
