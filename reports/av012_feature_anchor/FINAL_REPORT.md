# AV-012 Feature Anchor Final Report

The M2 attention block consumes Audio `shared_features` and Video `shared_features`; its raw anchor is the stored `audio_id2.logits` array. No unimodal checkpoint is loaded or called.

## Results

| Model | VAL Overall UAR ± SD | TEST Overall UAR ± SD |
|---|---:|---:|
| Original AV-012 M2 + L1 | 82.68 ± 3.89% | 80.76 ± 1.55% |
| New M2 + L1, stored Audio logits | 83.46 ± 4.34% | 80.89 ± 1.63% |

## Validation and TEST corpus/task UAR

| Component | VAL mean ± SD | TEST mean ± SD |
|---|---:|---:|
| care/depression | 86.13 ± 5.84% | 80.27 ± 2.01% |
| care/parkinson | 81.40 ± 12.77% | 83.14 ± 4.46% |
| wsm/depression | 76.25 ± 4.42% | 81.48 ± 2.27% |
| wsm/parkinson | 90.06 ± 1.50% | 78.67 ± 3.64% |

Selected epochs, config hashes, checkpoint hashes, all six metrics, and fold-level outputs are in `selected_winners.json` and `final_test.json`.
