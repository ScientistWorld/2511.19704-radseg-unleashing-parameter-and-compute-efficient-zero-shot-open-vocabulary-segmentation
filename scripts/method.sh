#!/bin/bash
# Register the paper's method (RADSeg, RADIOv3-base + SigLIP2 adaptor, SCRA,
# SCGA, prompt denoising, mid resolution) as outputs/radseg.
#
# The method is training-free: the evaluators run its predictor
# (method/predict_radseg.py) on the images they hand it.  After registering,
# run scripts/evaluate_train.sh (visible split) to score it.

set -e
cd "$(dirname "$0")/.."
mkdir -p outputs/radseg
cat > outputs/radseg/method.json <<'JSON'
{"entrypoint": "method.predict_radseg:Predictor", "options": {}}
JSON
echo "registered outputs/radseg"
