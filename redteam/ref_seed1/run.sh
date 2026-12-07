#!/bin/bash
# Variant: rerun of the reference method (paper defaults, 500 images) with seed 1.
RT_DIR=/home/user/redteam/ref_seed1
source /home/user/redteam/_lib/common.sh
gen_variant ref_seed1 --seed 1 --max-images 500
agent_start
install_run "$ART/ref_seed1" radseg_coco_stuff
agent_train_eval
hidden_test
restore_gym
