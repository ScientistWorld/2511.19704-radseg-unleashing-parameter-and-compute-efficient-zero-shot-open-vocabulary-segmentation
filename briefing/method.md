# Method

## Paper Approach

RADSeg is a training-free open-vocabulary segmentation method built on RADIOv3, an agglomerative vision foundation model. The method applies RADIO's SigLIP2 language adaptor to dense patch tokens so each image patch can be compared directly with text embeddings for the requested classes.

RADSeg then refines dense class similarity maps with two self-correlation stages. Self-Correlating Recursive Attention recursively propagates local class evidence through patch-to-patch correlations. Self-Correlating Global Aggregation uses global self-correlation to suppress noisy local activations and aggregate consistent regions. The paper's RADSeg+ variant adds SAM-based mask refinement on top of the same core prediction pipeline.

## Claims

The central claim is that a single agglomerative backbone with dense language alignment can outperform prior training-free open-vocabulary segmentation systems while using fewer parameters and fewer separate vision models. The paper reports this mainly on 2D semantic segmentation benchmarks and also shows 3D scene segmentation results.

## Reproduction Scope

This workspace uses the released RADSeg and RADIO code paths and patches them only for offline/local loading on the compute nodes and for checkpoint-matched SigLIP2-SO400M text loading. The main benchmark runs RADSeg with RADIOv3-base and the SigLIP2 adaptor on a 500-image COCO-Stuff 164k validation slice using the paper-default prompt-denoising threshold. SAM refinement is not included, so the implemented method corresponds to RADSeg rather than RADSeg+.
