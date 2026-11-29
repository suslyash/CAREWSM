# AV-010: advanced fusion, owner-run study

The owner supplied the advanced fusion implementation task on 2026-11-29 and
reserved training for their own tmux session. This explicit instruction supersedes
the historical AV-001 read-only implementation restriction. This delivery prepares
355 fold-runs; it does not claim training completion or an improvement.

## Run on this machine

The feature validity audit has already completed. From the repository root, after
reviewing the committed implementation, start the following commands yourself:

```bash
tmux new -s advanced-fusion
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python scripts/fusion/advanced_study.py run
.venv/bin/python scripts/fusion/advanced_study.py report
```

Detach with Ctrl-b, then d. Reattach with `tmux attach -t advanced-fusion`.
The same `run` command resumes the matrix. It skips completed, identity-verified
folds; a completed training run whose evaluation failed is evaluated again without
retraining. An incomplete training attempt is archived and restarted from its
fixed seed, not resumed from an arbitrary epoch. Failed jobs stop the launcher
with an error; fix the cause before resuming. A file lock prevents two launchers
from executing this matrix simultaneously. Do not change the checkout, configs,
features, or canonical split files during a study.

Runtime: `logs/fusion/advanced/<Chimera-generated-run-name>/` with `train.log`,
`summary.txt`, snapshots and `checkpoints/`. Launcher logs, source/config/audit
identities and selected-checkpoint results are in `logs/fusion/advanced/launcher/`.
The live ledger is `logs/fusion/advanced/run_ledger.csv`; the report command refreshes
the public report copy and all requested result tables. Runtime JSON includes
MLflow run ID and artifact URI. No predictions, raw identifiers or features are
committed. `report` may be run on partial results; partial variants are not ranked.

Read-only audit regeneration (required if source data deliberately change before
a new study) and configuration checks are:

```bash
.venv/bin/python scripts/fusion/advanced_study.py audit
.venv/bin/python scripts/fusion/advanced_study.py check
```

Generation is deterministic: `advanced_study.py generate` recreates the 355 YAMLs
and their hash manifest. It does not start training. Keep the initial source commit
for resuming this study; do not mix implementations in one matrix.

## Prespecified comparison

There are 14 text-containing variants for Text-Guided Fusion, 17 each for modality-
token attention, shared/private fusion and concatenation, plus six unimodal
controls. Across five folds this is 70 + 85 + 85 + 85 + 30 = 355 runs. No tuning,
additional optimizer runs or upstream retraining is part of this launch.

The primary comparator is the highest **five-fold mean VAL** audio control among
A1/A2/A4 on exactly the same complete-case cohort. The fusion winner and the best
configuration within each architecture/modality group are selected by VAL only.
The report answers the owner's requirement explicitly: did that selected model
improve **both VAL and descriptive TEST** against the matched audio control?
A positive VAL result alone does not satisfy that descriptive dual-gain objective.
TEST is never used to pick another model, threshold, experiment or stopping rule.
An improvement cannot be guaranteed.

Substantive VAL improvement means at least +0.010 overall UAR and no corpus/task
mean UAR reduction worse than -0.020. Paired fold deltas, sample SD and descriptive
95% t intervals are reported. These are not significance tests: folds share
training participants and repeatedly use the fixed TEST sets. Patient/Healthy
Recall and all other required metrics remain available for each corpus/task.
Historical audio VAL 0.832530 and TEST 0.788340 are context, not matched controls.

## Mechanisms and fixed training setup

- Text-guided: independent LayerNorm/projection; text-conditioned element-wise
  residual refinement of A and/or V; learned modality weights; projected-input
  residual mean; independent task heads. A+V is excluded from this architecture.
- Attention: one token per actual modality; four-head content-dependent attention
  across two or three tokens; contextual residual/normalization and learned
  pooling. There is no singleton fallback and no manufactured time axis.
- Shared/private: independent per-modality shared/private transforms; gated common
  shared vector; nonlinear common-conditioned gating of the common and private
  components; projected-input residual; independent heads. No contrastive or
  disentanglement objective or published-model reproduction is claimed.
- Controls: the same projections and independent heads, with concatenation + MLP;
  a single projected modality uses the same control classifier. These controls
  classify the existing representations; they do not retrain the upstream encoders.

All models use hidden width 64, GELU, dropout 0.1, AdamW 1e-4, weight decay 0,
batch 32, maximum 50 epochs, patience 7, clipping 1, seed 5 and existing masked
multitask BCE. Checkpoint/early-stopping monitor is exclusively
`val_mean_corpora_tasks/macro_recall`. LayerNorm is sample-local; no population
scaler or PCA is fitted. Per-configuration parameter counts are in
`model_capacity.csv`; capacity is comparable through a common width/head design,
not exactly parameter-matched. The projected audio contribution is retained in
all three fusion residuals; a separately trained audio-preserving residual
ablation is deferred rather than expanding the specified matrix.

Selected-checkpoint inference recomputes the six metrics on all four VAL/TEST
loaders. This handles the installed Chimera version's deferred TEST evaluation
without borrowing another epoch's TEST statistics. VAL-only zero-input modality
ablations and gate variation are persisted in runtime results. Zero-input ablation
is a distribution-shift diagnostic, not a retrained subset model or a claim of
missing-modality robustness. Attention/gates are also checked causally and for
nonzero gradients by synthetic tests.

## Input audit and scientific limits

All 313,920 source/sample/fold entries were examined. The audit distinguishes
missing, zero-byte, unreadable, schema mismatch, empty, invalid shape/dtype,
NaN/Inf and valid artifacts. Existing artifacts passed shape/dtype/finiteness;
exclusions were missing files. All configurations require all six valid sources
for their outer fold, including unimodal controls. `cohort_counts.csv` includes
exact per-corpus TRAIN/VAL/TEST counts, observed task counts and cohort hashes.
The private validity CSV retains sample IDs and artifact hashes under ignored
`logs/`; public artifacts contain aggregates only. No canonical splits or source
features were changed. Canonical fold TRAIN includes the historical development
rows already present in those folds; no new DEV union is performed.

Audio lineage is explicit in `configs/audio_feature_extraction/` and
`scripts/audio/python/audit_audio_feature_forward.py`:

| ID | Source configuration | Original feature families |
|---|---|---|
| A1 | B / deep | emotionmsp_embeds, emotionmsp_trajectories, trillsson4_1, wav2vec_xlsr300m |
| A2 | BP / deep_phon | B plus disvoice_phonation_static |
| A4 | BEPA / deep_egemaps_phon_artic | B plus egemaps_func, disvoice_phonation_static, disvoice_articulation_static |

These are supervised static 64-dimensional `shared_features`, not interchangeable
feature IDs or probability inputs. V4 is static 128-dimensional; T9/T10 are static
64-dimensional. Disease-specific features/logits/probabilities are never inputs.

The existing [lineage audit](../av_feature_lineage_audit/summary.md) and its
[fold/split leakage matrix](../av_feature_lineage_audit/upstream_leakage_matrix.csv)
remain applicable. Audio upstream models were trained within the same outer fold
and selected on its VAL according to issue #116 and extraction references. This
makes outer-TRAIN outputs in-sample and outer-VAL checkpoint-selection dependent;
fold names do not prove cross-fitting. Verified upstream FIT/SELECTION rosters
remain unavailable for all six sources, including TEST-overlap verification.
V4/T9/T10 training membership, text speaker roles, transcript origin and diagnosis
shortcut content remain unresolved. Legacy pickles do not contain text for a
lexical audit. No new transcripts, ASR or upstream training were produced.

WSM targets/masks were verified against authoritative `videos.csv`: missing task
labels stay unobserved. CARE uses the existing feature-audit target manifest:
CONTROL=(0,0), DEPRESSION=(1,0), PARKINSON=(0,1), both masks observed. This preserves
the existing experiment semantics; independent clinical evidence that the other
disease was observed negative is not supplied by `label_id`. This limitation is
explicit and is not silently resolved by changing labels. The current study is
**exploratory**, as permitted by the owner's task. It cannot establish leakage-free
or clinical superiority even if both reported scores increase. A defensible
confirmatory study would require verified clinical masks and upstream nested
cross-fitting inside each unchanged outer TRAIN, with a separate upstream budget.

## Verification and current evidence

The local handoff includes registry/config checks, mechanism/masking and report
selection tests, all-source audit, and real CARE/WSM CUDA forward/backward checks.
`real_batch_check.json` records 36 successful checks, zero optimizer steps and no
TEST inference. No training fold has been launched. Pending result CSVs and the
LaTeX skeleton deliberately contain no invented performance results.
