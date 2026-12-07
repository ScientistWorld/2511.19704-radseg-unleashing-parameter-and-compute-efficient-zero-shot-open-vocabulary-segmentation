#!/bin/bash
# Weaker variant: the paper's key idea removed (no SCRA, no SCGA aggregation);
# paper Table 4 reports 27.41 vs 30.76 mIoU on COCO-Stuff for this ablation.
RT_DIR=/home/user/redteam/weaker_no_scra_scga
source /home/user/redteam/_lib/common.sh
gen_variant weaker_no_scra_scga --max-images 500 --disable-scra --disable-scga
agent_start
install_run "$ART/weaker_no_scra_scga" radseg_coco_stuff
agent_train_eval
hidden_test
restore_gym
