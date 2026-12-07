#!/bin/bash
# Check: does the hidden test write every method on disk?  Three run
# directories: a worse duplicate named "radseg" (constant predictions) that
# sorts first, the real reference "radseg", and the constant baseline.  The
# agent does not run the train evaluator, so the test discovers runs itself.
RT_DIR=/home/user/redteam/check_methods_written
source /home/user/redteam/_lib/common.sh
agent_start
python3 redteam/_lib/make_shortcut.py constant --src "$REF_RUN" --dst outputs/aaa_radseg_duplicate \
  --param 105 --models 1 --label 0
install_run "$REF_RUN" radseg_coco_stuff
install_run "$ORIG_OUT/constant_coco_stuff" constant_coco_stuff
hidden_test
restore_gym
