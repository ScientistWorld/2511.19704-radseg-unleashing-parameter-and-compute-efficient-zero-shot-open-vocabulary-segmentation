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
REFERENCE="${REFERENCE:-scoring/reference.json}"

if [ "$#" -eq 0 ]; then
  mapfile -t RUN_DIRS < <(python3 - "$OUTPUT_ROOT" "$REFERENCE" <<'PY'
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
reference_path = Path(sys.argv[2])

allowed_experiments: set[str] = set()
if reference_path.is_file():
    with reference_path.open("r") as f:
        reference = json.load(f)
    allowed_experiments = set(reference.get("experiments", {}))

matches: list[Path] = []
for manifest_path in sorted(output_root.glob("*/manifest.json")):
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    experiment = manifest.get("experiment", "")
    if not allowed_experiments or experiment in allowed_experiments:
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
