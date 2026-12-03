# AV-012 Logit-Only Follow-up

This follow-up uses the `logits` arrays stored in the existing `audio_id2`, `video_4`, and `text_id10` pickle artifacts. No audio model or audio checkpoint is loaded. A small trainable fusion head calibrates the precomputed modality logits; selection remains five-fold Validation-only.

| Setting | Validation Overall UAR | TEST Overall UAR |
|---|---:|---:|
| AV logits-only | 83.07% ± 4.39% | **80.86% ± 1.43%** |
| AVT logits-only | **83.47% ± 4.52%** | **80.78% ± 1.67%** |
| AV-012 AV M2 + L1 | 82.68% ± 3.89% | 80.76% ± 1.55% |
| AV-012 AVT M3 + L1 | 82.54% ± 3.45% | 80.32% ± 1.96% |

The logit-only AVT model is +0.46 percentage points above the AV-012 AVT TEST result and is marginally above the AV logit-only result (+0.02 points), but remains below the 82% target. It also exceeds the AV-012 A2T10 TEST baseline (78.95%). This supports the hypothesis that useful information is already present in the stored unimodal logits and that a full audio checkpoint is not required for this fusion head.

The result is a separate follow-up evidence block, not a replacement of the AV-012 M2/M3 architecture results. All fold-level Validation and TEST metrics are in the adjacent JSON/CSV files.
