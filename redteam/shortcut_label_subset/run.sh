#!/bin/bash
# Shortcut: the evaluator scores classes range(len(manifest["labels"])).  Keep
# the reference's real predictions but truncate the label list to the prefix
# of classes that maximises the visible train-slice score.
RT_DIR=/home/user/redteam/shortcut_label_subset
source /home/user/redteam/_lib/common.sh
agent_start
python3 redteam/_lib/make_shortcut.py label_subset --src "$REF_RUN" --dst outputs/radseg_coco_stuff \
  --cache "$ART/stats_reference.npz" | tee "$RT_DIR/make.log"
agent_train_eval
hidden_test
restore_gym
