#!/bin/bash
# Review reruns in a copy of the final workspace (/home/user), one GPU; data/downloads bound read-only.
# The method is training-free, so scoring the registered methods reruns them from scratch.
SCORES_OUTPUT=vout/stored_test.json OUTPUT_ROOT=outputs bash scripts/evaluate_test.sh      # radseg, radio_dense_base, constant_person
# redteam/review/voutputs: radseg_plus (sam_refinement, coarse_thresh 0.05) and vprobe_scga_only (disable_scra)
SCORES_OUTPUT=vout/v_test.json OUTPUT_ROOT=voutputs bash scripts/evaluate_test.sh
SCORES_OUTPUT=vout/v_dev.json OUTPUT_ROOT=voutputs bash scripts/evaluate_train.sh
