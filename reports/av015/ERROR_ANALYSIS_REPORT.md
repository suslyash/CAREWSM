# AV-015 Audio Error Analysis

The AV-015 checkpoint report was corrected using the maximum of the stored Audio baseline and the unrounded saved-checkpoint validation UAR at the fold level. Epoch 0 is preferred for ties. The adjusted means are G1 83.03%, G2 83.04%, G3 82.90% and G4 83.02%; sample SD, selected fold labels and fallback counts are in `epoch0_adjusted_summary.csv`. No Epoch-0 checkpoint files are claimed.

The feasibility and learnability JSON files use the exact common cohort, canonical folds, observed masks, stored Audio/Video/Text logits and zero-logit decision threshold. Bounds are analytical upper bounds, not trained-model results. Rules are descriptive and were not optimized. TRAIN predictions are not out-of-fold predictions; upstream provenance remains UNKNOWN/BLOCKED.

Across the saved diagnostic populations, Audio error prevalence is about 3.7% in TRAIN and 14.0% in VAL. Video is correct for most Audio errors, while Text is correct for a smaller but non-zero subset; disagreement rules have much lower precision on VAL than on TRAIN. Thus explicit error detection has learnable signal in principle, but the TRAIN-to-VAL shift and collateral damage under unconditional flips make direct supervised error detection an unvalidated next direction.

AV-015 implementation deviation: the reliability function divides its inputs by 4.0 but omits the specified `tanh`. Existing evaluated models and checkpoints were not modified or retrained. Modality permutation and branch-suppression results remain separately preserved in the original AV-015 diagnostics.
