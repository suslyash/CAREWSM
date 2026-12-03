# AV-012 Final Report

AV-012 completed the full 60-run matrix: 3 architectures × 2 modality settings × 2 losses × 5 folds. All training and checkpoint selection used Validation Overall UAR only. The two winners were frozen before the single final TEST.

## Validation selection

| Setting | Winner | Validation Overall UAR |
|---|---|---:|
| AV (A2 + V4) | M2 Task-Aware Cross-Modal Attention + L1 weighted BCE | **82.68% ± 3.89%** |
| AVT (A2 + V4 + T10) | M3 Reliability-Aware Mixture of Experts + L1 weighted BCE | **82.54% ± 3.45%** |

All 12 configuration aggregates are in `validation_summary.csv`; all 60 fold records are in `validation_results.csv`. Frozen winner metadata, selected epochs, config hashes and checkpoint hashes are in `selected_winners.json`.

## Final TEST

| Winner | TEST Overall UAR ± SD | Target | Result |
|---|---:|---:|---|
| AV M2 + L1 | **80.76% ± 1.55%** | >80.41% | reached |
| AVT M3 + L1 | **80.32% ± 1.96%** | ≥82.00% | not reached |

| Winner | CARE Depression | CARE Parkinson | WSM Depression | WSM Parkinson |
|---|---:|---:|---:|---:|
| AV M2 + L1 | 82.04% | 82.57% | 80.21% | 78.23% |
| AVT M3 + L1 | 81.54% | 82.22% | 79.86% | 77.66% |

Patient/healthy recall breakdowns and all six metrics are stored in `final_test.json`.

## Conclusions

1. AV surpassed Audio-only A2 (79.19%), AV-011 E4 (79.72%), and the historical 80.41% reference: **80.76% TEST UAR**.
2. AVT did not reach 82.00% and did not surpass the selected AV model: **80.32% vs 80.76%**.
3. Video provides a measurable contribution in the selected AV model. The AV gain over AV-011 E4 is **+1.04 percentage points**.
4. Adding text to the AVT mixture did not improve the final TEST average. This is a fixed TEST observation, not a basis for changing the selected model.
5. The remaining weakness is patient recall, especially WSM Parkinson (AV 66.41%, AVT 64.12%). The next validation-only study should test a disease-specific reliability gate with a calibrated class-balanced loss, preserving the frozen anchors and the same five-fold selection rule.

## Logit-only follow-up

A separate follow-up used only the precomputed `logits` arrays from the existing audio, video, and text feature artifacts; no audio model or checkpoint was loaded. The AV logits-only model reached **83.07% ± 4.39% Validation** and **80.86% ± 1.43% TEST**. The AVT logits-only model reached **83.47% ± 4.52% Validation** and **80.78% ± 1.67% TEST**. Thus, stored unimodal logits are sufficient to reproduce and slightly improve the AV-012 TEST range, but AVT still remains below the 82% target. Details are in `reports/av012/logit_fusion/LOGIT_FUSION_REPORT.md`.
## Corrected M2 logit-only comparison

The earlier logit-only follow-up used a simple weighted logit head and did not
implement AV-012 M2. The corrected experiment keeps M2 Cross-Modal Attention +
L1 and feeds it only the saved audio/video logits. It reached Validation
Overall UAR **82.68% ± 3.83%** and TEST Overall UAR **80.21% ± 1.56%**, compared
with the original M2 values **82.68% ± 3.89%** and **80.76% ± 1.55%**. Details
and fold-level evidence are in `reports/av012/logit_m2/LOGIT_M2_REPORT.md`.
