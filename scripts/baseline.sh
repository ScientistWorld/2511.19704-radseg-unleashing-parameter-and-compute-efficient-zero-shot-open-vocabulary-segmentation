#!/bin/bash
# Register the constant-label sanity baseline (every pixel = "person") as
# outputs/constant_person.  Scored by scripts/evaluate_train.sh / evaluate_test.sh.

set -e
cd "$(dirname "$0")/.."
mkdir -p outputs/constant_person
cat > outputs/constant_person/method.json <<'JSON'
{
  "description": "Constant-label baseline: every pixel is assigned the class 'person'",
  "command": ["python3", "baseline/predict_constant.py", "--label", "person"],
  "param_count_M": 0,
  "vision_models": 0
}
JSON
echo "registered outputs/constant_person"
