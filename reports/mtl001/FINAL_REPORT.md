# MTL001 — Final Scientific Report

## 1. Scope and research question

MTL001 compares eight multitask controllers on three fixed multimodal architectures. The matrix contains 24 configurations × 5 folds = 120 completed runs. This reporting completion did not retrain a model and did not run TEST inference.

## 2. Fixed architectures

Publication names: M1: Audio Logits + GRAF (A2V4); M2: Audio Logits + GRAF (A2V4T10); M3: Audio Logits + GRAF (V4T9). GRAF means Gated Residual Attention Fusion. M1 uses Audio A2 and Video V4; M2 adds Text T10; M3 uses Video V4 and Text T9, with Audio entering only through the stored Audio-logit anchor. Original fusion mechanisms and initialization were preserved.

## 3. MTL methods and matrix

S1 Equal, S2 Static-STCH, S3 Progress, S4 RA-STCH, S5 GradNorm, S6 PCGrad, S7 CAGrad, and S8 DB-MTL were applied to every architecture. [`all_results_by_fold.csv`](all_results_by_fold.csv) contains exactly 120 canonical records. [`aggregate_results.csv`](aggregate_results.csv) contains all 24 configurations with five-fold mean and sample SD for VAL and existing TEST results.

## 4. Data and selection discipline

Training used canonical joint CARE+WSM folds. Validation remains corpus-specific and TEST fields remain separate from validation selection inputs. The original run selected checkpoints using validation and then automatically produced descriptive TEST JSON. No prospective configuration-level freezing was implemented during the original matrix execution.

[`selected_winners.json`](selected_winners.json) records configuration hashes, checkpoint hashes, fold identities, selected epochs, full fold evidence, and epoch-0 comparisons. Aggregate validation winners are M1/S6 PCGrad, M2/S1 Equal, and M3/S6 PCGrad. All 120 selected checkpoint epochs match the epochs recorded in the existing TEST results.

## 5. Main and disease-specific results

[`validation_summary.csv`](validation_summary.csv) and [`test_summary.csv`](test_summary.csv) provide the compact 24-configuration comparison. TEST values are descriptive and were not used for selection. [`validation_publication_table.csv`](validation_publication_table.csv) and [`test_publication_table.csv`](test_publication_table.csv) contain 24 configurations with Depression, PD, and Average rows. Each cell is a five-fold mean ± sample SD; Average values are computed within each fold before aggregation.

## 6. Matched Equal controls

[`paired_mtl_comparison.csv`](paired_mtl_comparison.csv) reports paired fold-level Overall Macro Recall differences against the same-architecture Equal control. [`paired_mtl_comparison_disease.csv`](paired_mtl_comparison_disease.csv) reports matched CARE/WSM disease-specific Macro Recall, Patient Recall, and Healthy Recall differences with mean, sample SD, and fold improvement/worsening counts.

## 7. Epoch-0-protected validation

[`epoch0_adjusted_summary.csv`](epoch0_adjusted_summary.csv) contains the actual selected-trained versus Epoch-0 validation values for all 120 runs and the per-fold protected choice (`max(epoch0, trained)`, ties preferring Epoch 0). Fallback counts are M1: 16/40, M2: 17/40, M3: 14/40, 47/120 overall. These validation-only choices do not replace checkpoints used for existing TEST evaluations.

## 8. Parameter ownership

[`parameter_ownership.json`](parameter_ownership.json) and [`model_capacity.csv`](model_capacity.csv) derive ownership from the loaded model and bound loss. M1/M3 each have 29,956 parameters: 29,568 shared, 194 Depression-private, and 194 Parkinson-private. M2 has 34,244: 33,856 shared, 194 Depression-private, and 194 Parkinson-private. Query slices are included in task-private counts; every trainable element is accounted for exactly once.

## 9. Validation-only modality and residual diagnostics

[`modality_contribution.csv`](modality_contribution.csv) and [`modality_contribution.json`](modality_contribution.json) contain within-corpus feature permutations for matched Equal controls and validation winners, deduplicated when Equal is also the winner. The stored Audio anchor is fixed. Rows report per-modality UAR changes, observed prediction changes, and disease Macro/Patient/Healthy Recall effects.

[`residual_analysis.csv`](residual_analysis.csv) and [`residual_analysis.json`](residual_analysis.json) report Audio-anchor versus fused predictions, corrected/damaged anchor decisions, changed predictions, residual magnitudes, and Patient/Healthy Recall effects. These diagnostics use existing checkpoints and validation only.

## 10. Precision and limitations

The original `summary.txt` values are rounded to four decimals and combined runtime log values to six decimals. Runtime logs do not preserve full-precision disease-by-cohort metrics for every selected epoch; therefore disease-specific tables use the precision actually available and are not represented as full-precision evidence. Epoch-0 metrics are read from full-precision `epoch0_validation.json` records. No rounded summary value is silently labeled full precision.

Fixed TEST cohorts have been reused across campaigns. TEST remains descriptive evidence, and upstream supervised feature provenance remains UNKNOWN/BLOCKED where recorded by audit. No new search, architecture change, training, TEST inference, PR, or merge was performed.
