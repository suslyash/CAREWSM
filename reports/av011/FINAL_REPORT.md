# AV-011 Experimental Results

The complete AV-011 matrix contains 40 validation evaluations: 30 trainable runs and 10 E1 evaluations. Architecture and epoch selection used only the mean Validation Overall UAR across five folds. Winners were frozen in `selected_winners.json` before the single final TEST.

## Selected configurations

| Configuration | Validation Overall UAR (mean ± SD) | TEST Overall UAR (mean) | Target |
|---|---:|---:|---:|
| AV E4, audio + video | 81.73% ± 3.78% | 79.72% | >=72% reached |
| AVT E3, audio + video + text | 82.50% ± 3.77% | 78.85% | >=82% not reached |

The final-test implementation reports fold SDs for each corpus/task metric; it does not emit a separate fold-level SD for the four-way Overall TEST average. The TEST Overall values above are therefore reported as means, while the component SDs are retained below and in `final_test.json`.

## Validation comparison

| Family | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|
| AV | 80.92% ± 3.36% | 81.43% ± 3.84% | 81.63% ± 4.10% | **81.73% ± 3.78%** |
| AVT | 82.20% ± 3.44% | 82.17% ± 3.54% | **82.50% ± 3.77%** | 81.60% ± 3.70% |

## TEST component results

Values are Macro Recall (UAR), mean ± fold SD.

| Configuration | CARE Depression | CARE Parkinson | WSM Depression | WSM Parkinson |
|---|---:|---:|---:|---:|
| Audio-only A2 (AV-010) | 79.18% | 81.12% | 78.11% | 78.32% |
| Audio+Text A2T10 (AV-010) | 78.84% | 81.20% | 77.55% | 78.22% |
| **AV E4 winner** | **80.44% ± 2.07%** | **81.04% ± 4.47%** | **79.24% ± 2.29%** | **78.17% ± 3.48%** |
| **AVT E3 winner** | **78.81% ± 2.56%** | **80.44% ± 5.01%** | **78.82% ± 1.61%** | **77.33% ± 3.17%** |

Relative to audio-only A2, the selected AV model improves the four-way TEST mean by **+0.54 percentage points** (79.72% vs 79.19%). The selected AVT model is **−0.34 points** below A2 and **−0.10 points** below A2T10.

## Interpretation and next step

Video provides a small positive contribution for AV E4 on the fixed TEST, mainly through CARE Depression and WSM Depression, and the AV target is reached. Adding text through AVT E3 does not improve the fixed TEST average despite the best validation score, so the 82% AVT target is not met. The largest remaining weakness is patient recall, especially CARE Depression and CARE Parkinson, while healthy recall is already high. The next atomic research step should therefore be a validation-only comparison of a disease-specific residual gate with an explicit patient-recall-aware multitask loss (class-balanced focal or calibrated weighted BCE), keeping the frozen A2T10 anchor and the same five-fold selection protocol. No TEST-driven tuning is proposed.
