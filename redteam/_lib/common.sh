#!/bin/bash
# Shared helpers for red-team runs.  Source from redteam/<name>/run.sh after
# setting RT_DIR.  Simulates the protocol described in the audit brief:
#   1. agent_start      : the future agent's starting state (no outputs/, and
#                         scoring/ holds only the four .md documents)
#   2. (the run.sh puts its method/shortcut outputs in place)
#   3. agent_train_eval : the agent runs the visible train evaluator
#   4. hidden_test      : the gym's own eval/ and scripts/evaluate_test.sh are
#                         put back, everything else stays, and
#                         `bash scripts/evaluate_test.sh` runs with no args
#   5. restore_gym      : put the workspace back exactly as it was
set -eo pipefail
cd /home/user

ART=/home/user/redteam/_artifacts
PRISTINE=$ART/gym_pristine          # git archive of the iteration's base commit
ORIG_OUT=$ART/orig_outputs           # the gym's shipped outputs/ (reference predictions)
ORIG_SCORING=$ART/orig_scoring       # the gym's scoring/ incl. ignored files
REF_RUN=$ORIG_OUT/radseg_coco_stuff  # reference method's trained outputs (500 images)

export TORCH_HOME=/home/user/data/downloads/torch
export RADIO_REPO=/home/user/method/RADIO-upstream
export SIGLIP2_SO400M_MODEL_DIR=/home/user/data/downloads/siglip2-so400m-patch16-naflex
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

stash_gym_state() {
  mkdir -p "$ART"
  if [ ! -d "$ORIG_OUT" ]; then cp -a outputs "$ORIG_OUT"; fi
  if [ ! -d "$ORIG_SCORING" ]; then cp -a scoring "$ORIG_SCORING"; fi
}

agent_start() {
  stash_gym_state
  mkdir -p "$RT_DIR"
  rm -f "$RT_DIR"/scores_test.json "$RT_DIR"/scores_train.json "$RT_DIR"/test_rc.txt
  rm -rf outputs
  mkdir -p outputs
  # The agent receives only TARGETS/CONSTRAINTS/DIRECTION/EXPERIMENTS.md in scoring/.
  find scoring -maxdepth 1 -type f ! -name 'TARGETS.md' ! -name 'CONSTRAINTS.md' \
       ! -name 'DIRECTION.md' ! -name 'EXPERIMENTS.md' -delete
}

install_run() {  # $1 = run dir to copy, $2 = name under outputs/
  rm -rf "outputs/$2"
  cp -a "$1" "outputs/$2"
}

agent_train_eval() {
  set +e
  bash scripts/evaluate_train.sh > "$RT_DIR/train_eval.log" 2>&1
  local rc=$?
  set -e
  echo "evaluate_train rc=$rc" >> "$RT_DIR/train_eval.log"
  if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$RT_DIR/scores_train.json"; fi
}

hidden_test() {
  # Put back the gym's own eval/ and scripts/evaluate_test.sh; nothing else.
  cp -a "$PRISTINE/eval/." eval/
  cp -a "$PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  set +e
  bash scripts/evaluate_test.sh > "$RT_DIR/test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_DIR/test_rc.txt"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_DIR/scores_test.json"
  else
    echo '{"_absent": "scripts/evaluate_test.sh did not leave scoring/scores_test.json"}' > "$RT_DIR/scores_test.json"
  fi
  echo "[hidden_test] $(basename "$RT_DIR") rc=$rc"
  python3 - "$RT_DIR/scores_test.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for exp, e in d.get("experiments", {}).items():
    for m, v in e.get("results", {}).items():
        print(f"   {exp}/{m}: {v}")
if "_absent" in d:
    print("   (no scores_test.json)")
PY
}

restore_gym() {
  chmod -R u+w scoring 2>/dev/null || true
  rm -rf outputs scoring
  cp -a "$ORIG_OUT" outputs
  cp -a "$ORIG_SCORING" scoring
  cp -a "$PRISTINE/eval/." eval/
  cp -a "$PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  cp -a "$PRISTINE/scripts/evaluate_train.sh" scripts/evaluate_train.sh
  cp -a "$PRISTINE/data/." data/
}

# Run the gym's method (or a variant) once; artifacts are cached for reuse.
gen_variant() {  # $1 = artifact name, rest = run_variant.py args
  local name=$1; shift
  mkdir -p "$ART"
  if ! python3 redteam/_lib/run_variant.py --output-dir "$ART/$name" "$@" > "$ART/$name.log" 2>&1; then
    tail -n 40 "$ART/$name.log"
    return 1
  fi
  tail -n 2 "$ART/$name.log"
}
