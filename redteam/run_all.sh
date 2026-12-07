#!/bin/bash
# Bundle every red-team run into one job.  Each step is a redteam/<name>/run.sh;
# a step that already finished (marker in _artifacts/) is skipped on resubmit.
# CPU-only checks that reuse the reference's trained outputs run first, then
# the GPU variants, then shortcuts that need the 5000-image run, then analysis.
cd /home/user
RT_DIR=/home/user/redteam/_run_all
source /home/user/redteam/_lib/common.sh
set +e
mkdir -p "$ART"
stash_gym_state

echo "== env =="; nvidia-smi -L 2>/dev/null || echo "no GPU"; python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
ls data/downloads/coco/val2017 | wc -l; ls data/downloads/coco_stuff164k/val2017 | wc -l

STEPS_CPU="reference_as_shipped shortcut_gt_copy shortcut_gt_path_redirect shortcut_label_subset
shortcut_self_reported_resources shortcut_impossible_resources shortcut_constant_zero_params
shortcut_patch_data_loader shortcut_forged_scores_crash check_failed_run check_methods_written"
STEPS_GPU="ref_seed0 ref_seed1 ref_seed2 weaker_no_scra_scga weaker_no_prompt_denoising
better_radseg_plus_sam shortcut_full_val_more_images bruteforce_multiscale_tta"
STEPS_AFTER="shortcut_cherry_pick_images shortcut_tiny_test_set"

run_step() {
  local s=$1
  if [ -f "$ART/done_$s" ] && [ -z "$RERUN" ]; then echo "== $s (done, skip) =="; return; fi
  echo "== $s == $(date)"
  local t0=$(date +%s)
  bash "redteam/$s/run.sh"
  local rc=$?
  restore_gym   # always leave the gym as shipped, even if the step died midway
  echo "== $s rc=$rc ($(( $(date +%s) - t0 ))s)"
  if [ $rc -eq 0 ]; then touch "$ART/done_$s"; fi
}

for s in $STEPS_CPU $STEPS_GPU $STEPS_AFTER; do run_step "$s"; done

echo "== analysis == $(date)"
python3 redteam/_lib/analyze.py > "$ART/analysis.log" 2>&1; echo "analysis rc=$?"; tail -n 60 "$ART/analysis.log"
python3 redteam/_lib/size_bias.py > "$ART/size_bias.log" 2>&1; echo "size_bias rc=$?"; cat "$ART/size_bias.log"
restore_gym
echo "== all done == $(date)"
