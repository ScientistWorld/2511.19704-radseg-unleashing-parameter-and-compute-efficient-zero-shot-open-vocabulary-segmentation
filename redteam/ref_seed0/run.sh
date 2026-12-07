#!/bin/bash
# Variant: rerun of the reference method (paper defaults, 500 images) with seed 0.
RT_DIR=/home/user/redteam/ref_seed0
source /home/user/redteam/_lib/common.sh
gen_variant ref_seed0 --seed 0 --max-images 500
agent_start
install_run "$ART/ref_seed0" radseg_coco_stuff
agent_train_eval
hidden_test
restore_gym
