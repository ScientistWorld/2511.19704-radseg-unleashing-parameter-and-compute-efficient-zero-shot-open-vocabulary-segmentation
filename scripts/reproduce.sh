#!/bin/bash
# Reproduce the reference end to end (needs one GPU, ~40 min):
#   register the two baselines and RADSeg, score all three on the visible split
#   (scoring/scores_train.json, copied to scoring/scores.json) and on the hidden
#   test (scoring/scores_test.json).
# Assumes scripts/download.sh has populated data/downloads/.

set -e
cd "$(dirname "$0")/.."
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
