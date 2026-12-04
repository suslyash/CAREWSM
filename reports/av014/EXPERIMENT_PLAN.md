# AV-014 experiment plan

The study uses one common complete-case cohort, fixed CARE/WSM folds, weighted masked BCE, seed 5, AdamW, CUDA mixed precision, and validation-only checkpoint selection. F1–F7 differ only in modality source, shared-feature usage, or the final Audio anchor specified by the task prompt.

The primary AVT winner is selected among F4, F5, and F7 by unrounded five-fold mean Overall UAR, with tie order F4, F5, F7. TEST evaluation is performed only after the selected manifest is frozen.
