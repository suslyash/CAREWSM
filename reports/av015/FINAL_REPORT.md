# AV-015 Validation Report

AV-015 trained the prespecified 20-run AVT matrix (G1–G4, five canonical folds each) from scratch with Audio, Video and Text sources. No additional AV/AT training and no TEST evaluation were performed.

## Validation results

| Configuration | Validation Overall UAR |
|---|---:|
| G1 | 82.78 ± 4.14% |
| G2 | 82.69 ± 4.02% |
| G3 | 82.52 ± 3.89% |
| G4 | 82.62 ± 3.99% |
| Stored Audio | 82.85% |

All four trained configurations are below the stored Audio baseline and below the AV-012 Validation reference of 83.46%. Therefore the mandatory Validation eligibility criteria fail and the protocol correctly stops before TEST evaluation.

Epoch-0 checks on all 20 folds reproduced stored Audio logits exactly (`max_abs_error = 0.0`). The trained checkpoints were selected by Validation monitor; Epoch 0 was retained as the protection baseline in `epoch0_validation.json`.

## Diagnostics

Validation permutation results are in `diagnostics.json`. Across all candidate/fold/corpus/task observations, Text permutation changed UAR by mean −0.09 pp and Video permutation by mean −0.92 pp. These are diagnostic effects only and do not establish TEST benefit.

For G2–G4, branch suppression was run on the selected Validation checkpoints. The both-branches-suppressed condition reproduces the Audio anchor within numerical tolerance; individual suppression results and task UAR are stored in the same JSON. Corrections remain bounded by the configured budgets and total bound of 2.0 logits.

The negative result is decisive under the prespecified gate: no candidate exceeded Audio or AV-012 Validation, so no winner is TEST-eligible. Historical TEST evidence was not revisited.

## Reproducibility

Training logs are under `logs/fusion/av015/`; configs are under `configs/fusion/av015/`. Upstream feature provenance remains UNKNOWN/BLOCKED as required by the repository protocol.
