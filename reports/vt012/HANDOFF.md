# VT012 Validation Handoff

## Scope

VT1–VT6, five canonical folds each, joint CARE/WSM training. TEST was evaluated only for the two Validation winners, VT5 and VT6.
Selection monitor: `val_mean_corpora_tasks/macro_recall`.

## Completion

Completed runs: 30/30.
Pure VT winner by mean Validation Overall UAR: **VT5** (0.835337 ± 0.044201).
The epoch-0 values are protected baselines and are not interpreted as fusion evidence.

## Validation summary

| Configuration | Primary VAL Overall UAR | Epoch-0 VAL Overall UAR | Folds |
|---|---:|---:|---:|
| VT5 | 0.835337 ± 0.044201 | 0.828478 ± 0.037683 | 5 |
| VT6 | 0.833918 ± 0.043281 | 0.828478 ± 0.037683 | 5 |
| VT1 | 0.639092 ± 0.040315 | 0.636064 ± 0.033313 | 5 |
| VT4 | 0.637811 ± 0.044393 | 0.609766 ± 0.031132 | 5 |
| VT2 | 0.636794 ± 0.037712 | 0.636064 ± 0.033313 | 5 |
| VT3 | 0.633630 ± 0.043883 | 0.605145 ± 0.035625 | 5 |

## Evidence files

- `validation_fold_results.csv`: fold-level selected checkpoints, metrics, sample counts and hashes.
- `validation_summary.csv`: configuration-level mean and sample SD.
- Runtime `train.log`, `summary.txt`, epoch-0 JSON and checkpoints remain under `logs/fusion/vt012/`.

## TEST gate

TEST was evaluated only for VT5 and VT6 after Validation selection. The complete TEST evidence is in `test_results.csv` and `FINAL_REPORT.md`.
