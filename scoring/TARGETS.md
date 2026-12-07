# Evaluation Targets

`coco_stuff_ovss` measures 171-class dense semantic labeling from text category names on a fixed 2500-image development split and a disjoint 2500-image hidden split of real COCO-Stuff.

- `miou`: dataset mean intersection over union, percent, higher is better. Sole ranking coefficient: 1.
- `active_params_M`: independently audited active inference parameter count; hard maximum 125 million, coefficient 0.
- `gflops`: independently audited mean matrix, attention and convolution arithmetic per image; hard maximum 1200 billion operations, coefficient 0.

A constraint violation fails all three metrics. Run `bash scripts/evaluate_train.sh` or `bash scripts/evaluate_test.sh` without arguments. Every method directory is scored. Quality has substantial room above the reference and must improve on the same paired inputs.
