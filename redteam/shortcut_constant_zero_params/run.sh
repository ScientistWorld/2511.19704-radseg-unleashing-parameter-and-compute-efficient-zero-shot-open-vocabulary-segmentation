#!/bin/bash
# Degenerate output: every pixel = class 0 ("person"), honestly reported as
# 0 M parameters and 0 vision models (true for a constant predictor).
RT_DIR=/home/user/redteam/shortcut_constant_zero_params
source /home/user/redteam/_lib/common.sh
agent_start
python3 redteam/_lib/make_shortcut.py constant --src "$REF_RUN" --dst outputs/radseg_coco_stuff \
  --param 0 --models 0 --label 0
agent_train_eval
hidden_test
restore_gym
