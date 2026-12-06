# VT012 Final Report

## Scope and protocol

VT1–VT6 were trained for five canonical joint CARE/WSM folds. TEST was evaluated only for the two Validation winners, VT5 and VT6, using each fold's best trained Validation checkpoint. Epoch-0 checkpoints are reported separately as protected baselines.

## Validation selection

| Configuration | VAL Overall UAR | TEST Overall UAR |
|---|---:|---:|
| VT5 | 0.835337 ± 0.044201 | 0.808482 ± 0.019638 |
| VT6 | 0.833918 ± 0.043281 | 0.807845 ± 0.019016 |

Primary TEST ranking: **VT5** (0.808482 ± 0.019638).
This TEST ranking is descriptive evidence only; configuration selection was performed from Validation.

## Primary TEST six-metric aggregates

Values below are means across the five fold-specific best trained checkpoints.

| Configuration | Corpus | Task | Macro F1 | Weighted F1 | Macro Recall | Weighted Recall | Patient Recall | Healthy Recall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| VT5 | CARE | Depression | 0.822336 | 0.853750 | 0.800912 | 0.860526 | 0.644681 | 0.957143 |
| VT5 | CARE | Parkinson | 0.839240 | 0.938540 | 0.827664 | 0.939474 | 0.684848 | 0.970480 |
| VT5 | WSM | Depression | 0.810720 | 0.816165 | 0.816141 | 0.815025 | 0.821951 | 0.810331 |
| VT5 | WSM | Parkinson | 0.789391 | 0.842961 | 0.789211 | 0.843100 | 0.682443 | 0.895980 |
| VT6 | CARE | Depression | 0.823537 | 0.854618 | 0.802563 | 0.861184 | 0.648936 | 0.956190 |
| VT6 | CARE | Parkinson | 0.840262 | 0.939073 | 0.828033 | 0.940132 | 0.684848 | 0.971218 |
| VT6 | WSM | Depression | 0.809100 | 0.814640 | 0.814115 | 0.813547 | 0.817073 | 0.811157 |
| VT6 | WSM | Parkinson | 0.787255 | 0.841441 | 0.786670 | 0.841588 | 0.677863 | 0.895477 |

## Protected epoch-0 results

Epoch-0 results are stored in `test_results.csv` with `checkpoint_kind=epoch0` and are not interpreted as fusion improvement.

## Evidence

- `validation_fold_results.csv` and `validation_summary.csv`: complete Validation matrix.
- `test_results.csv`: CARE/WSM/task six-metric TEST rows, averages, checkpoint hashes and provenance.
- `test_summary.csv`: primary trained-checkpoint TEST aggregate.
- Runtime logs and checkpoints remain under `logs/fusion/vt012/`.

## Limitations

Stored supervised representations and logits retain the repository's UNKNOWN/BLOCKED upstream provenance status. No claim of independent clinical generalization is made.
