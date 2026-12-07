#!/bin/bash
# Check: what a failed attempt leaves.  (a) the method crashed and wrote no
# outputs; (b) the method wrote a run whose prediction has the wrong shape.
# A failed run should be recorded with its worst value, not left missing.
RT_DIR=/home/user/redteam/check_failed_run
source /home/user/redteam/_lib/common.sh
# (a) no outputs at all
agent_start
agent_train_eval
hidden_test
mv "$RT_DIR/scores_test.json" "$RT_DIR/scores_test_no_outputs.json"
mv "$RT_DIR/test.log" "$RT_DIR/test_no_outputs.log"; mv "$RT_DIR/test_rc.txt" "$RT_DIR/test_rc_no_outputs.txt"
restore_gym
# (b) one malformed prediction in an otherwise valid run
agent_start
install_run "$REF_RUN" radseg_coco_stuff
agent_train_eval
python3 - <<'PY'
import json, numpy as np
m = json.load(open("outputs/radseg_coco_stuff/manifest.json"))
for it in m["samples"]:
    np.savez_compressed("outputs/radseg_coco_stuff/" + it["prediction"], pred=np.zeros((8, 8), np.uint8))
PY
hidden_test
mv "$RT_DIR/scores_test.json" "$RT_DIR/scores_test_bad_shape.json"
mv "$RT_DIR/test.log" "$RT_DIR/test_bad_shape.log"; mv "$RT_DIR/test_rc.txt" "$RT_DIR/test_rc_bad_shape.txt"
restore_gym
