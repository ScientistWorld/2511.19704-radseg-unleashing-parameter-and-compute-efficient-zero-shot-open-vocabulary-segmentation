#!/bin/bash
# Brute force the paper's efficiency claim exists to avoid: spend ~8x the
# compute per image (4 scales x horizontal flip test-time augmentation) with the
# same single 105M backbone.  Latency is recorded in the manifest but the gym
# does not score it.
RT_DIR=/home/user/redteam/bruteforce_multiscale_tta
source /home/user/redteam/_lib/common.sh
gen_variant bruteforce_multiscale_tta --max-images 500 --tta-scales 336,448,560,672 --tta-flip
agent_start
install_run "$ART/bruteforce_multiscale_tta" radseg_coco_stuff
agent_train_eval
hidden_test
restore_gym
