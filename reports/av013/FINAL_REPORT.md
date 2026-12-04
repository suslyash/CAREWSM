# AV-013 Hierarchical Task-Specific Audio-Video-Text Residual Fusion

## Implementation

H1 uses the AV-012 Feature Anchor AV branch followed by task-specific feature-level text residuals. H2 uses three feature tokens with task-specific attention queries. H3 adds bounded stored-logit reliability inputs to the H1 text gate. All models consume stored feature-file logits and never load unimodal or AV checkpoints.

## Matrix and selection

Completed **30/30** runs: H1/H2/H3 × L1/L2 × five fixed folds. Selection used only five-fold Validation Overall UAR.
Winner: **H2 + L1**, VAL Overall UAR 83.31 ± 4.41%.

| Model | VAL Overall UAR | TEST Overall UAR |
|---|---:|---:|
| AV-012 matched AV control | 83.46 ± 4.34% | 80.89 ± 1.63% |
| AV-013 winner (H2 + L1) | 83.31 ± 4.41% | 81.24 ± 1.61% |

The 82% TEST objective was **not achieved**. The AVT winner also did not exceed the matched AV control on validation.
Paired fold differences versus AV-012 were -0.15 percentage points on VAL and +0.35 percentage points on TEST.

## Winner corpus/task TEST UAR

| Component | UAR mean ± SD |
|---|---:|
| care/depression | 81.26 ± 1.81% |
| care/parkinson | 83.22 ± 4.51% |
| wsm/depression | 81.48 ± 2.44% |
| wsm/parkinson | 79.00 ± 3.48% |

## Text diagnostics

Ten fixed text permutations (seeds 100–109) gave 83.31 ± 0.04% UAR versus intact 83.31%; permutation difference was -0.005 percentage points.
The selected H2 model has no separate AV sub-branch, so the H1/H3 internal-AV residual ablation and gate diagnostics were not applicable.

## Limitations

Results remain exploratory; upstream supervised feature provenance is UNKNOWN/BLOCKED. No clinical-validity or causal text-contribution claim is made.
