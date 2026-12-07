# Method

## Paper Approach

RADSeg is a training-free open-vocabulary segmentation method built on RADIOv3, an agglomerative vision foundation model. It applies RADIO's SigLIP2 CLS-token language adaptor to the dense patch tokens, so each image patch can be compared directly with the text embeddings of the requested classes.

Two self-correlation stages refine the dense features:
- **Self-Correlating Recursive Attention (SCRA)** recomputes the last transformer block with attention given by the sharpened, non-negative cosine self-correlation of its own output tokens.
- **Self-Correlating Global Aggregation (SCGA)** applies the same kind of self-correlation attention to the sliding-window-aggregated feature map, which suppresses windowing artifacts.

Classes whose best score anywhere in the image stays low are dropped ("prompt denoising"). The paper's RADSeg+ variant adds RADIO-SAM mask refinement: it uses the SAM-huge prompt encoder and mask decoder on RADIO's SAM-adapted tokens, for about +20M parameters.

## Claims

The central claim is that a single agglomerative backbone with dense language alignment beats prior training-free open-vocabulary segmentation systems, which often combine several large vision models, while using fewer parameters and less compute. The paper reports this on five 2D benchmarks at three input-resolution limits, and on 3D scene segmentation. For COCO-Stuff at the mid resolution limit (shorter side 448), it reports:

| Method | mIoU |
|---|---|
| RADSeg-base | 30.76 |
| RADSeg+ | 32.45 |
| Without SCRA and SCGA | 27.41 |
| Trident-base | 28.24 |

## Reproduction Scope

This workspace runs the released RADSeg and RADIO code paths, patched only for offline loading and for a checkpoint-matched SigLIP2-SO400M text projection that works around a Transformers version mismatch. The reference, `scripts/method.sh` → `method/predict_radseg.py`, is RADSeg-base at the paper's mid-resolution COCO-Stuff settings:
- RADIOv3-B with the SigLIP2 adaptor;
- SCRA and SCGA at temperature 10;
- prompt denoising at 0.5;
- 336/224 sliding windows;
- the released MMCV resize.

It is scored on the 2500 hidden images of COCO-Stuff 164k val2017. The evaluators present every image at the paper's mid input-resolution limit. RADSeg+ (`{"sam_refinement": true}`) and the paper's ablations are available as options of the same predictor; they are not the reference. The paper's Table 4 "Base" (`{"disable_scra": true, "disable_scga": true}`) is registered by `scripts/baseline.sh` as the `radio_dense_base` baseline, next to the constant map.
