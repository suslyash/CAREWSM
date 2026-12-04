# AV-014 Final Report — Residual Failure Analysis

AV-014 used the existing 35 completed Validation runs and preserved the historical frozen TEST evidence. No model was retrained, no feature was re-extracted, and no new TEST evaluation was run in this completion.

## Validation selection

| Configuration | Overall Validation UAR |
|---|---:|
| F1 | 75.48 ± 5.35% |
| F2 | 82.49 ± 3.95% |
| F3 | 82.54 ± 3.86% |
| F4 | 73.42 ± 6.22% |
| F5 | 73.73 ± 6.04% |
| **F7** | **74.45 ± 5.21%** |

F7 was the selected disease-specific AVT candidate. Relative to F5, F7 improves Validation by **+0.72 percentage points** and the preserved TEST result by **+1.29 percentage points** (72.98% versus 71.69%). The previous report sentence claiming TEST deterioration was incorrect.

The corrected machine-readable tables are `validation_summary.csv`, `validation_results.csv`, and `run_ledger.csv`. Missing upstream provenance remains explicitly UNKNOWN/BLOCKED.

## First-epoch degradation

The selected checkpoints for F1, F4, F5 and F7 are epoch 1 in every fold. The stored Audio-logit Validation baseline is 82.85% mean UAR across the same fold/corpus/task observations. The corrected means from the frozen checkpoints are F1 75.48%, F3 82.54%, F5 73.73%, and F7 74.45%.

Fresh-model checks on real Validation batches give an exact Audio-logit initialization (`initialization_max_abs_error = 0.0` for every evaluated configuration, fold and corpus). Thus the first-epoch loss of F1/F5/F7 is not caused by a non-equivalent initial state. The saved residual diagnostics use the actual batch tensors and auxiliary outputs and are in `residual_analysis.json`.

Across all Validation corpus/task/fold observations:

| Configuration | Corrected UAR | Audio errors corrected | Correct Audio predictions damaged | Changed predictions | Gate mean |
|---|---:|---:|---:|---:|---:|
| F1 | 75.48% | 744 | 994 | 15.32% | 0.926 |
| F3 | 82.54% | 208 | 163 | 3.39% | 0.763 |
| F5 | 73.73% | 764 | 1,132 | 16.81% | 0.940 |
| F7 | 74.45% | 714 | 1,066 | 15.73% | 0.922 |

F1/F5/F7 residuals are large relative to the Audio anchor: median effective residual magnitudes are commonly about 4–5 logit units, while median Audio absolute logits are about 3–4 units; the saved per-task 90th/95th/99th percentiles and residual-to-anchor ratios are the authoritative detail. The high damage counts and gate values near one verify that fusion frequently overwrote a correct Audio decision. F3 is the counterexample: its residual changed only 3.39% of predictions and retained the Audio-level UAR.

The exact epoch-wise per-run `summary.txt` artifacts requested by the protocol are absent (0 files). The existing `tmux-restart.log` contains 310 combined epoch records and was inspected; it is retained as the only epoch-trajectory source. No missing per-run loss values were invented.

## Modality diagnostics

`modality_contribution.json` records Validation-only F7 Video and Text permutations for seeds 100–109, separately by corpus, task and fold, using joint representation/logit permutations and the original observed-label masks. It reports intact/permuted overall and corpus/task UAR, Patient Recall, Healthy Recall, final-logit differences and changed predictions.

`unimodal_complementarity.json` now includes Audio–Video, Audio–Text and Audio–Video–Text theoretical Oracle UAR and class-specific error complementarity. Oracle values are upper bounds obtained by choosing a correct unimodal prediction when one exists; they are not achievable fusion estimates.

## Capacity and interpretation

F7 has 208,784 total and active parameters; no instantiated F7 parameter is unused in forward computation. The AV-012 `FeatureAnchoredM2` reference has 29,956 parameters. F7 is therefore approximately seven times larger. The simpler AV-012 architecture remains preferable on the available evidence: it is materially smaller and its established AV-012 result is stronger than the degraded AVT residual variants.

Verified conclusions are that the Audio anchor was exactly reproduced at initialization, F1/F5/F7 moved far from that anchor during the first epoch, and those residuals damaged more correct Audio predictions than they corrected. Video-containing residual configurations deteriorated in F1/F4/F5/F7; the diagnostics establish the observed failure pattern, while optimization instability, feature scaling and residual-head conditioning remain hypotheses rather than newly tested causes. Text and Video usefulness is therefore limited to the stored complementarity/permutation evidence and cannot be claimed from TEST selection. Excluding shared features helped F7 relative to F5 by the stated margins, but did not restore the Audio baseline or the 82% objective.

## Evaluation integrity

Historical `selected_winners.json` and `final_test.json` were not overwritten. Future final-test verification is now bound to the frozen `final_test_manifest.json`, which records the winner, prespecified controls, config hashes and checkpoint hashes. The corrected command was not executed.

Across the 100 seeded permutations, Video permutation changed F7 UAR by mean **−6.85 pp** (SD 5.63 pp), while Text permutation changed it by mean **−0.02 pp** (SD 0.74 pp). These are permutation effects on the trained F7 checkpoint, not evidence that either modality can be fused successfully. The stored-logit complementarity file shows theoretical Audio–Video, Audio–Text and three-modality Oracle values; those upper bounds are substantially higher than the observed residual fusion and therefore do not demonstrate achievable gains.
