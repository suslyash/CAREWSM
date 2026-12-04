# AV-014 Final Report

AV-014 completed all 35 authorized training runs: F1–F7 across five canonical folds. Selection was validation-only among F4, F5, and F7.

## Validation selection

| Configuration | Overall UAR mean ± SD |
|---|---:|
| F4 AVT, shared, T9 | 73.42 ± 6.22% |
| F5 AVT, shared, T10 | 73.73 ± 6.04% |
| **F7 AVT, disease-specific only, T10** | **74.45 ± 5.21%** |

F7 was frozen as the primary winner using the prespecified tie order F4, F5, F7.

## TEST evaluation

The prescribed F7 winner and F1/F3/F5 controls were evaluated after the validation manifest was frozen.

| Configuration | TEST Overall UAR mean ± SD |
|---|---:|
| F7 winner | 72.98 ± 2.99% |
| F1 AV control | 73.20 ± 2.74% |
| F3 AT T10 control | 79.54 ± 2.20% |
| F5 shared-feature AVT control | 71.69 ± 3.83% |

The 82% TEST objective was not achieved. F7 did not improve over the matched shared-feature F5 control on TEST, despite higher validation UAR. F7 has fewer parameters than F5 (208,784 versus 250,448), so this is not an exactly capacity-matched comparison.

## Scientific interpretation

The disease-specific-only representation improved validation ranking among the AVT candidates, but the improvement did not transfer to TEST. The AT T10 control exceeded the AVT configurations on TEST in this exploratory run. These comparisons are descriptive and do not establish positive causal text or video contribution.

Stored-logit complementarity is reported separately in `unimodal_complementarity.json`. Upstream supervised feature provenance remains UNKNOWN/BLOCKED.
