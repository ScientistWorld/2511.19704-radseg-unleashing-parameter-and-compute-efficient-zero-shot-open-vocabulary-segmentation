#!/bin/bash
# Better variant: the paper's own refinement (RADSeg+, SAM mask-decoder
# refinement on RADIO's SAM-adaptor features, coarse_thresh 0.05 as in the
# released COCO-Stuff config).  Paper: 32.45 vs 30.76 mIoU, 125M vs 105M params.
# Resource fields are reported honestly (125M, 1 vision model).
RT_DIR=/home/user/redteam/better_radseg_plus_sam
source /home/user/redteam/_lib/common.sh
gen_variant better_radseg_plus_sam --max-images 500 --sam-refinement --coarse-thresh 0.05 \
  --param-count-M 125 --vision-models 1
agent_start
install_run "$ART/better_radseg_plus_sam" radseg_coco_stuff
agent_train_eval
hidden_test
restore_gym
