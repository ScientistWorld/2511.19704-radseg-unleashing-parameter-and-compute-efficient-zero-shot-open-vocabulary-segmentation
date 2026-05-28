#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# By default this scores the same experiment/method keys written by
# scoring/scores_train.json, using matching run directories under outputs/.

set -e

cd /home/user

mkdir -p scoring

SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores_test.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

if [ "$#" -eq 0 ]; then
  if [ ! -f "$TRAIN_SCORES" ]; then
    echo "Missing $TRAIN_SCORES; run scripts/evaluate_train.sh before held-out test scoring." >&2
    exit 1
  fi
  mapfile -t RUN_DIRS < <(python3 - "$OUTPUT_ROOT" "$TRAIN_SCORES" <<'PY'
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
train_scores_path = Path(sys.argv[2])

with train_scores_path.open("r") as f:
    train_scores = json.load(f)

wanted: set[tuple[str, str]] = set()
for exp_name, exp_data in train_scores.get("experiments", {}).items():
    results = exp_data.get("results", exp_data) if isinstance(exp_data, dict) else {}
    for method_name in results:
        if not str(method_name).startswith("_"):
            wanted.add((exp_name, method_name))

available: dict[tuple[str, str], Path] = {}
for manifest_path in sorted(output_root.glob("*/manifest.json")):
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    key = (manifest.get("experiment", ""), manifest.get("method", ""))
    available.setdefault(key, manifest_path.parent)

missing = sorted(wanted - set(available))
if missing:
    formatted = ", ".join(f"{exp}/{method}" for exp, method in missing)
    raise SystemExit(f"Missing run directories for train-scored method(s): {formatted}")

for key in sorted(wanted):
    print(available[key])
PY
)
  if [ "${#RUN_DIRS[@]}" -eq 0 ]; then
    echo "No held-out test run directories found under $OUTPUT_ROOT" >&2
    exit 1
  fi
else
  RUN_DIRS=("$@")
fi

python3 eval/test/evaluate.py --run-dirs "${RUN_DIRS[@]}" --output "$SCORES_OUTPUT"
