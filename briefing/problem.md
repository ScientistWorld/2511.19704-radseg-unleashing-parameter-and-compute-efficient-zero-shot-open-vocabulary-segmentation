# Problem Definition

## Research Question

Can a zero-shot vision system produce accurate pixel-level semantic masks for arbitrary text categories without task-specific segmentation training?

## Why It Matters

Open-vocabulary segmentation is useful when a deployed robot, mapping system, or image analysis tool must recognize categories that were not fixed at training time. A good solution should work from natural language class names and remain practical enough to run on ordinary accelerators.

## Success Criteria

A successful system should obtain strong mean intersection-over-union on held-out semantic segmentation images, compare favorably to training-free open-vocabulary baselines, and preserve efficiency constraints such as low active parameter count and arithmetic work.
