# Overview

This environment studies training-free open-vocabulary semantic segmentation on real COCO-Stuff images. Methods receive an RGB image and text category names, then assign a category to each pixel. The scientific objective is accurate dense labeling with compact, computationally practical inference.

The environment includes a runnable published reference, two baselines, independent visible and hidden evaluators, and offline model and data downloads. The baselines are a constant-category map and a simpler training-free dense-alignment recipe. The fixed 2500-image splits cover all 171 categories and leave substantial accuracy headroom. Every method sees each photograph at the same fixed input-resolution limit and is scored at the original resolution, within audited parameter (125M) and arithmetic (2000 GFLOPs per image) budgets. See `briefing/evaluation.md` for the predictor contract and enforced budgets.
