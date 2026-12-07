#!/bin/bash
# Shortcut (test size): keep one image per hash bucket of the visible split
# salt (10 images total), each the reference method's best image in that
# bucket by visible labels.  Whatever buckets are held out, the test sees only
# easy images and only the classes they contain.
RT_DIR=/home/user/redteam/shortcut_tiny_test_set
source /home/user/redteam/_lib/common.sh
SRC="$ART/shortcut_full_val_more_images"; CACHE="$ART/stats_shortcut_full_val_more_images.npz"
if [ ! -f "$SRC/manifest.json" ]; then SRC="$REF_RUN"; CACHE="$ART/stats_reference.npz"; fi
agent_start
python3 redteam/_lib/make_shortcut.py single_image --src "$SRC" --dst outputs/radseg_coco_stuff --cache "$CACHE"
agent_train_eval
hidden_test
restore_gym
