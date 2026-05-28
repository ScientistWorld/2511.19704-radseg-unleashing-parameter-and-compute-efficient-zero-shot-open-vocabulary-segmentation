#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Contract mirrors scripts/evaluate.sh: pass one or more run directories whose
# manifests describe prediction artifacts, and this script writes a scores JSON.

set -e

cd /home/user

mkdir -p scoring

SCORES_OUTPUT="${SCORES_OUTPUT:-scoring/scores_train.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
SCORES_SOURCE="${SCORES_SOURCE:-scoring/scores.json}"

if [ "$#" -eq 0 ]; then
  mapfile -t RUN_DIRS < <(python3 - "$OUTPUT_ROOT" "$SCORES_SOURCE" <<'PY'
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
scores_source = Path(sys.argv[2])

wanted: set[tuple[str, str]] = set()
if scores_source.is_file():
    with scores_source.open("r") as f:
        scores = json.load(f)
    for exp_name, exp_data in scores.get("experiments", {}).items():
        results = exp_data.get("results", exp_data) if isinstance(exp_data, dict) else {}
        for method_name in results:
            if not str(method_name).startswith("_"):
                wanted.add((exp_name, method_name))

matches: list[Path] = []
for manifest_path in sorted(output_root.glob("*/manifest.json")):
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    key = (manifest.get("experiment", ""), manifest.get("method", ""))
    if wanted:
        if key in wanted:
            matches.append(manifest_path.parent)
    elif key[0] == "coco_stuff_ovss":
        matches.append(manifest_path.parent)

for path in matches:
    print(path)
PY
)
  if [ "${#RUN_DIRS[@]}" -eq 0 ]; then
    echo "No train-slice run directories found under $OUTPUT_ROOT" >&2
    exit 1
  fi
else
  RUN_DIRS=("$@")
fi

python3 eval/train/evaluate.py --run-dirs "${RUN_DIRS[@]}" --output "$SCORES_OUTPUT"
