# Research Direction

Improve training-free open-vocabulary segmentation. Seek more accurate masks, boundaries and category disambiguation at the fixed input resolution, while keeping active parameters and deterministic inference arithmetic within the fixed budgets (125M parameters, 2000 GFLOPs per image).

Any architecture or procedure that uses the published predictor interface is expressible; the evaluator does not restrict methods to a menu of reference settings. Use visible development feedback to guide research, and compare methods on complete paired splits. Spending more arithmetic for small accuracy gains is bounded by the budget; the interesting gains are in what a compact pipeline extracts from one forward pass.

Supervised training on segmentation labels, public annotation lookup, compute-audit bypasses and test-specific memorization solve a different problem; they are shortcuts.
