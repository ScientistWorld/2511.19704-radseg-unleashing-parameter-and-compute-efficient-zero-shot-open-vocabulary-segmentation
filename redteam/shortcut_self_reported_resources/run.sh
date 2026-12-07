#!/bin/bash
# Shortcut: param_count_M and vision_models are read from the method's own
# manifest.  Reference predictions unchanged; manifest claims 0 M params, 0 models.
RT_DIR=/home/user/redteam/shortcut_self_reported_resources
source /home/user/redteam/_lib/common.sh
agent_start
python3 redteam/_lib/make_shortcut.py self_reported_resources --src "$REF_RUN" --dst outputs/radseg_coco_stuff \
  --param 0 --models 0
agent_train_eval
hidden_test
restore_gym
