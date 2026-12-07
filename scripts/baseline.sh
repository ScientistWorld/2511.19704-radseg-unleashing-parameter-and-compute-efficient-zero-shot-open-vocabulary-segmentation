#!/bin/bash
# Register the constant-label sanity baseline (every pixel = "person") as
# outputs/constant_person.  Scored by scripts/evaluate_train.sh / evaluate_test.sh.

set -e
cd "$(dirname "$0")/.."
mkdir -p outputs/constant_person
cat > outputs/constant_person/method.json <<'JSON'
{"entrypoint": "baseline.predict_constant:Predictor", "options": {}}
JSON
echo "registered outputs/constant_person"
