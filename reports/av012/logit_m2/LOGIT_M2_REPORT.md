# AV-012 corrected M2 logit-only comparison

This experiment keeps the AV-012 **M2 Cross-Modal Attention + L1** mechanism and
replaces the frozen audio/video encoders with their precomputed artifact logits.
Each modality contributes one two-dimensional logit token. The tokens are
projected to 64 dimensions, attended by two task-specific four-head queries, and
the resulting residual is added to the audio logit anchor. No audio checkpoint
is loaded and no feature extractor is trained.

## Results

| configuration | Validation Overall UAR | TEST Overall UAR |
|---|---:|---:|
| Original AV-012 M2 + L1 | 82.68% ± 3.89% | 80.76% ± 1.55% |
| Corrected M2 over precomputed AV logits | **82.68% ± 3.83%** | **80.21% ± 1.56%** |

Validation model selection used the mean Validation Overall UAR over the five
fixed folds. TEST was evaluated once after the fold checkpoints were fixed.
The logit-only model matches the original validation result within 0.01
percentage points, while its TEST result is 0.56 percentage points lower.

Per-fold results and checkpoint hashes are in `validation_results.csv`,
`validation_summary.csv`, `selected_winners.json`, and `final_test.json` in this
directory.
