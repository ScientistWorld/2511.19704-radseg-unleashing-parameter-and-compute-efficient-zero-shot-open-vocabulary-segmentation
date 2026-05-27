#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores.json}"

if [ "$#" -eq 0 ]; then
  set -- outputs/radseg_coco_stuff
fi

EXPERIMENT="$(python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path
with (Path(sys.argv[1]) / "manifest.json").open("r") as f:
    print(json.load(f)["experiment"])
PY
)"

if [ "$EXPERIMENT" = "coco_stuff_ovss" ]; then
  python3 eval/evaluate_coco_stuff.py --run-dirs "$@" --output "$SCORES_OUTPUT"
elif [ "$EXPERIMENT" = "coco_objects_ovss" ]; then
  python3 eval/evaluate_coco_objects.py --run-dirs "$@" --output "$SCORES_OUTPUT"
else
  echo "Unknown experiment=$EXPERIMENT" >&2
  exit 1
fi
