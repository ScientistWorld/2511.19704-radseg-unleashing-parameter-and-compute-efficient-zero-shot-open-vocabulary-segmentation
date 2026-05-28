#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# By default this discovers run directories under outputs/. If train-slice
# scores exist, they are used only to keep the method set aligned.

set -e

cd /home/user

mkdir -p scoring

SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores_test.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"
REFERENCE="${REFERENCE:-scoring/reference.json}"

if [ "$#" -eq 0 ]; then
  mapfile -t RUN_DIRS < <(python3 - "$OUTPUT_ROOT" "$TRAIN_SCORES" "$REFERENCE" <<'PY'
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
train_scores_path = Path(sys.argv[2])
reference_path = Path(sys.argv[3])

def wanted_from(path: Path) -> set[tuple[str, str]]:
    wanted: set[tuple[str, str]] = set()
    if not path.is_file():
        return wanted
    with path.open("r") as f:
        scores = json.load(f)
    for exp_name, exp_data in scores.get("experiments", {}).items():
        results = exp_data.get("results", exp_data) if isinstance(exp_data, dict) else {}
        for method_name in results:
            if not str(method_name).startswith("_"):
                wanted.add((exp_name, method_name))
    return wanted

wanted = wanted_from(train_scores_path)

allowed_experiments: set[str] = set()
if reference_path.is_file():
    with reference_path.open("r") as f:
        reference = json.load(f)
    allowed_experiments = set(reference.get("experiments", {}))

available: dict[tuple[str, str], Path] = {}
for manifest_path in sorted(output_root.glob("*/manifest.json")):
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    key = (manifest.get("experiment", ""), manifest.get("method", ""))
    available.setdefault(key, manifest_path.parent)

if wanted:
    missing = sorted(wanted - set(available))
    if missing:
        formatted = ", ".join(f"{exp}/{method}" for exp, method in missing)
        raise SystemExit(f"Missing run directories for requested method(s): {formatted}")
    for key in sorted(wanted):
        print(available[key])
else:
    for key, path in sorted(available.items()):
        if not allowed_experiments or key[0] in allowed_experiments:
            print(path)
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
