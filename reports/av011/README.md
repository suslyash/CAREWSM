# AV-011 Audio-Anchored Multimodal Fusion

This is a separate exploratory study branched from AV-010 commit
`2f2d22b5b29fa8ed74057082016e88a9d6c31377`. AV-010 reports and runtime files are
not modified. The study keeps the audio forecast fixed and learns only small
video corrections.

## Commands

From the repository root:

```bash
.venv/bin/python scripts/fusion/av011_study.py generate
.venv/bin/python scripts/fusion/av011_study.py check
.venv/bin/python scripts/fusion/av011_study.py run
.venv/bin/python scripts/fusion/av011_study.py validate
.venv/bin/python scripts/fusion/av011_study.py final-test
```

`run` trains E2--E4 and evaluates every E1--E4 configuration on VAL only.
`validate` aggregates the five folds and freezes `selected_winners.json`.
`final-test` is the only command that opens TEST and evaluates the two frozen
winners. Re-running `final-test` does not rewrite the winner file.

For multiple GPUs, launch one process per disjoint fold/configuration after
generating the matrix; for example, use
`.venv/bin/python scripts/fusion/av011_study.py run --kinds AV --modes e2 --folds 0`
on one GPU and change the fold on another. Never run the same configuration
concurrently. The launcher is intentionally sequential by default so that its
checkpoint and result files remain idempotent and easy to audit. An interrupted
`run` resumes by skipping result files already present.

The DataModule uses `strict_test_split=true`: VAL loaders contain only
`val_care` and `val_wsm`, while TEST loaders are exposed separately. Training
and validation therefore cannot evaluate TEST. All decisions use the four
component VAL Macro Recall mean. The final TEST result is descriptive only.

All results remain exploratory because upstream supervised-feature FIT/
SELECTION provenance, text shortcut risk and outer-fold cross-fitting remain
unresolved. Residual corrections are trained on base-model predictions made on
the original fold TRAIN population; a confirmatory study should use out-of-fold
TRAIN predictions.
