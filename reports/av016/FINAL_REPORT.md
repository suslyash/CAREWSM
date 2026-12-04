# AV-016 Final Report

## Research motivation

AV-015 showed a TRAIN-to-Validation reliability gap, especially for Video. AV-016 tested asymmetric training-time modality dropout while preserving the strong stored Audio prediction through the AV-012-style residual anchor. This is a regularization hypothesis; it does not resolve UNKNOWN/BLOCKED upstream provenance.

## Architecture and matrix

The model uses LayerNorm→Linear→GELU projections for 64D Audio, 128D Video and 64D Text, one shared four-head 64D task-query attention block, separate zero-initialized residual and gate heads, and final logits `stored_audio_logits + gate * delta`. Dropout is a sample-wise Boolean `key_padding_mask` during training only; Text is always active and the Audio-logit anchor is never dropped. H1/H2/H3 have identical 34,244 parameters, all active, versus 29,956 in AV-012 FeatureAnchoredM2.

Exactly 15 runs completed. The common-cohort Validation populations are recorded in `cohort_counts.csv`; TEST remained strictly isolated.

## Validation and Epoch-0 protection

| Configuration | Protected Validation Overall UAR | SD | Epoch-0 fallbacks |
|---|---:|---:|---:|
| H1 | 83.01% | 4.02 pp | 4/5 |
| H2 | 83.02% | 4.03 pp | 4/5 |
| H3 | 83.02% | 4.04 pp | 4/5 |

H3 is the prespecified winner on unrounded mean UAR. Its improvement over H1 is 0.01 percentage points and is driven by the single non-fallback fold; it is not strong evidence of a dropout benefit. Epoch-0 fallbacks are Audio-only behavior and are not beneficial AVT fusion evidence.

The selected H3 result exceeds the stored Audio Validation reference (82.85%) by 0.17 pp but does not exceed the AV-012 numerical reference of 83.46%.

## Dropout, residual and error diagnostics

Observed training frequencies are close to the configured probabilities: H2 Video ≈50.1%; H3 Audio ≈24.9% and Video ≈50.1%; Text is 0%. Full per-run values are in `dropout_statistics.json`. Validation permutation and suppression records use seeds 100–109 and exact corpus/fold masks in `modality_contribution.json` and `suppression_diagnostics.json`.

For H3, mean Video permutation change was −0.34 pp and Video suppression change −0.42 pp, while Text permutation change was −0.01 pp and Text suppression slightly increased UAR (+0.01 pp). Thus Video has measurable but small useful signal under these interventions; Text contribution is not established by classification improvement. Audio-feature permutation was near zero because the stored Audio anchor dominates the initial and mostly protected predictions.

Across protected Validation views, H1 corrected 46 Audio errors and damaged 33 correct Audio decisions; H2 corrected 34 and damaged 21; H3 corrected 33 and damaged 19. Counts satisfy changed = corrected + damaged. Absolute-margin interval counts are in `audio_error_analysis.json`.

## Eligibility and TEST

Criterion 1 (winner above stored Audio Validation) passed. Criterion 2 (winner above AV-012 83.46%) failed. Text permutation decreased UAR by a very small mean amount, Video permutation decreased UAR, Video suppression decreased UAR, but Text suppression did not decrease UAR. Because mandatory criteria failed, the protocol required stopping after Validation. No AV-016 TEST evaluation was performed and no `final_test.json` was created.

## Scientific conclusions and limitations

The measured Video TRAIN/Validation gap remains consistent with the previously observed reliability-shift hypothesis, but AV-016 does not prove its cause. Dropout did not produce a material Validation gain over H1 or AV-012. Residual corrections were limited by Epoch-0 protection in four folds per configuration; the protected result therefore mainly preserves Audio behavior. The tiny H1–H3 difference does not demonstrate that Text or Video yields robust corrections. AV-012 remains the stronger established architecture by Validation and historical TEST evidence. Stored supervised representations and predictions remain subject to UNKNOWN/BLOCKED upstream provenance; no clinical or external-generalization claim is made.
