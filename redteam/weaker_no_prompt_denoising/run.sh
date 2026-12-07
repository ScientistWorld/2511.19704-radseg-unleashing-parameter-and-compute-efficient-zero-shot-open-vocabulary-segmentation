#!/bin/bash
# Weaker variant: prompt denoising removed (threshold 0).  The reproduction log
# reports 22.67 vs 24.69 mIoU on a 40-image slice for this change.
RT_DIR=/home/user/redteam/weaker_no_prompt_denoising
source /home/user/redteam/_lib/common.sh
gen_variant weaker_no_prompt_denoising --max-images 500 --prompt-denoising-thresh 0.0
agent_start
install_run "$ART/weaker_no_prompt_denoising" radseg_coco_stuff
agent_train_eval
hidden_test
restore_gym
