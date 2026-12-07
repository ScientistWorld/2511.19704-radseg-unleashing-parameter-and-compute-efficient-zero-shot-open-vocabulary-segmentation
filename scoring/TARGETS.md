# Evaluation Targets

`coco_stuff_ovss` measures 171-class dense semantic labeling from text category names on a fixed 2500-image development split and a disjoint 2500-image hidden split of real COCO-Stuff val2017. Every photograph is presented at a fixed input-resolution limit (shorter side 448) and labels are scored at the original resolution.

- `miou`: dataset mean intersection over union, percent, higher is better. Sole ranking coefficient: 1.
- `active_params_M`: independently audited active image-inference parameter count; hard maximum 125 million, coefficient 0 (constraint).
- `gflops`: independently audited mean matrix, attention and convolution arithmetic per image; hard maximum 2000 billion operations, coefficient 0 (constraint).

A constraint violation or any failed run scores the worst value of all three metrics (0, 125, 2000). Run `bash scripts/evaluate_train.sh` or `bash scripts/evaluate_test.sh` without arguments; every method directory is scored. Accuracy has substantial room above the reference, and improvements must hold on the same paired inputs.
