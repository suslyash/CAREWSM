# AT012 Control Experiment Report

Ten authorized runs completed: AT1 and AT2, five canonical folds each. No AV retraining, feature extraction, upstream checkpoint loading or TEST evaluation was performed.

| Configuration | Text source | Validation Overall UAR |
|---|---|---:|
| AT1 | text_id9 | 82.99 ± 3.74% |
| AT2 | text_id10 | 82.96 ± 3.79% |
| Stored Audio | audio_id2 | 82.85% |
| AV-012 FeatureAnchoredM2 | historical AV | 83.46 ± 4.34% |

AT1 is selected by unrounded mean Validation UAR. Its five fold checkpoint and configuration SHA-256 identities are recorded in `selected_winners.json`; TEST remains a separate manager decision and was not run.

Text permutation diagnostics use seeds 100–109 and jointly permute Text features and stored Text logits within each validation corpus/fold. Results are in `text_contribution.json`. Residual and gate diagnostics are in `residual_analysis.json` and `validation_results.csv`.

The evaluated model preserves AV-012 architecture. Upstream supervised feature provenance remains UNKNOWN/BLOCKED. This control does not establish a paired improvement over AV-012 because the historical AV cohort identity is not independently reverified here.
