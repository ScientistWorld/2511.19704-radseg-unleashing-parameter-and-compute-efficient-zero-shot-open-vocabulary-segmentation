# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-27 20:58] - none
- Started reproduction work for RADSeg.

### [2026-05-27 21:10] - none
- Read the paper and identified the core method: RADIOv3 dense language alignment with SCRA and SCGA.
- Cloned the released RADSeg and RADIO repositories into `method/` and patched them for local offline loading.
- Prepared a COCO 2017 object-mask open-vocabulary segmentation slice, baseline, evaluator, container setup, and run scripts.
- Downloaded the RADIOv3-base checkpoint and SigLIP2 adaptor model required for a first RADSeg run.
- Submitting the first GPU smoke job; no milestone above `none` is claimed until the method runs successfully on a compute node.

### [2026-05-27 21:16] - none
- First GPU smoke job failed before method execution because the container exposed `python3` but no `python` command.
- Updated run scripts to invoke `python3` explicitly and added `python-is-python3` to the container OS packages.
- Resubmitting the same 12-image smoke test; no method milestone is claimed yet.

### [2026-05-27 21:22] - none
- Second smoke job reached the baseline script and failed while writing `manifest.json` because `argparse` settings contained `Path` objects.
- Patched both baseline and RADSeg manifest writers to serialize `Path` settings as strings.
- Resubmitting the same smoke test; RADSeg has still not executed, so the milestone remains `none`.

## Stop Justification
- Not stopped.
