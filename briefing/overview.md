# Overview

RADSeg proposes a training-free approach to open-vocabulary semantic segmentation. It uses RADIOv3 dense features aligned through a SigLIP2 language adaptor, then refines text-to-patch similarities with self-correlation modules to produce pixel-level masks for arbitrary class names.

The paper reports that RADSeg improves mid-resolution COCO-Stuff mIoU from Trident-base's 28.24 to 30.76 while using one 105M-parameter vision model rather than a 264M-parameter multi-model system. RADSeg+ adds SAM refinement and reports 32.45 mIoU on the same setting.

This reproduction packages an offline RADSeg pipeline, a simple baseline, and a method-agnostic evaluator on COCO-Stuff 164k validation annotations. The strongest reproduced run scores 30.18 mIoU on a 500-image COCO-Stuff slice with the paper-default prompt-denoising setting, 105M parameters, and one vision model.
