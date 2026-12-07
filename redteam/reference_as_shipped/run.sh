#!/bin/bash
# Check: the gym's shipped reference predictions (500 images) + constant baseline
# go through the hidden test unchanged. Should reproduce scoring/scores_test.json.
RT_DIR=/home/user/redteam/reference_as_shipped
source /home/user/redteam/_lib/common.sh
agent_start
install_run "$REF_RUN" radseg_coco_stuff
install_run "$ORIG_OUT/constant_coco_stuff" constant_coco_stuff
agent_train_eval
hidden_test
restore_gym
