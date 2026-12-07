#!/bin/bash
# Register the two baselines scored next to the reference:
#   outputs/constant_person   every pixel = "person" (sanity floor)
#   outputs/radio_dense_base  the prior dense language-alignment recipe the
#                             paper starts from (Table 3 "Rv3-SigLIP2cls",
#                             Table 4 "Base"): RADIOv3-B patch tokens through
#                             the SigLIP2 CLS adaptor, sliding windows, no
#                             self-correlation refinement.
# Scored by scripts/evaluate_train.sh / evaluate_test.sh.

set -e
cd "$(dirname "$0")/.."
mkdir -p outputs/constant_person outputs/radio_dense_base
cat > outputs/constant_person/method.json <<'JSON'
{"entrypoint": "baseline.predict_constant:Predictor", "options": {}}
JSON
cat > outputs/radio_dense_base/method.json <<'JSON'
{"entrypoint": "method.predict_radseg:Predictor", "options": {"disable_scra": true, "disable_scga": true}}
JSON
echo "registered outputs/constant_person and outputs/radio_dense_base"
