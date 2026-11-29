# AV-010 Advanced Fusion Research Report

**EXPLORATORY: upstream FIT/SELECTION and text shortcut provenance remain unresolved.**

Completed selected-checkpoint evaluations: 0/355; complete variants: 0/71.

All model, feature and audio-control selections use five-fold mean VAL Macro Recall only. TEST is descriptive. Results are not evidence of leakage-free generalization.

The common cohort requires valid shared_features for all six sources. The fixed folds, two observed-label masks, equal masked BCE, seed 5 and fixed 50-epoch budget are preserved. Statistics use sample SD (ddof=1). Paired t intervals are descriptive: folds are not independent, especially because the fixed TEST sets recur. No significance claim is made.

Historical audio VAL 0.832530 and TEST 0.788340 are context only; the primary comparator is the strongest VAL-selected matched audio control. No historical cohort equality is assumed.

No complete five-fold fusion/audio comparison is available. No improvement is claimed.

## VAL-selected configurations

| Configuration | VAL UAR mean ± SD | Descriptive TEST UAR mean ± SD |
|---|---:|---:|

All six metrics and all four corpus/task components are in aggregate_results.csv. Selected-checkpoint runtime JSON records contain VAL-only zero-input modality ablations (distribution-shift probes, not retrained missing-modality models) and gate variation on a fixed VAL batch. They do not authorize extra training or TEST-driven changes.
