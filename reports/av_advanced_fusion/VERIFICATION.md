# AV-010 local verification

Date: 2026-11-29. No training or optimizer update was executed.

- `advanced_study.py generate`: 355 unique configurations and deterministic hash manifest.
- `advanced_study.py check`: all 355 configurations validated and model factories instantiated through Chimera builders; 71 parameter counts recorded.
- `advanced_study.py audit`: all 313,920 source/sample/fold entries examined; 309,150 valid and 4,770 missing. No existing file failed schema, dtype, shape or finiteness checks. Profile isolation passed in every fold. Canonical split and target-manifest fingerprints recorded.
- Real CUDA forward/backward: 36 checks covering every supported modality set and architecture on CARE and WSM VAL batches; finite masked loss, `[32,2]` outputs, parameter gradients present; zero optimizer steps. See `real_batch_check.json`.
- `OMP_NUM_THREADS=2 .venv/bin/python -m pytest tests/test_av010_advanced_fusion.py tests/test_av002_trimodal_data.py tests/test_av003_trimodal_models.py tests/test_av005_fusion_sweep.py -q`: **46 passed**, five third-party deprecation warnings.
- Tests demonstrate cross-modal content effects on attention/contextual representations, text effects on channel gates, nonzero gradients, missing-label masking, exact matrix/cohort policy, corrupt-artifact classification, VAL-only audio selection, selected-checkpoint evaluation through the installed Trainer, and interruption/resume without duplicate training. The resume test uses simulated subprocess artifacts; it is not a completed real fold.
- Black check passed on all seven touched/new Python files; compileall and `git diff --check` passed.
- `advanced_study.py report`: **0/355 completed, 0/71 complete variants**; all 355 initial ledger rows PENDING. Result CSVs contain headers only; LaTeX contains no invented results.

Data access was read-only: authoritative metadata, observed-label manifest and
static representation pickles, including TEST validity/coverage auditing. Real
model checks used VAL batches only; no real TEST predictions were computed.
Raw data, identifiers, embeddings, checkpoints and MLflow databases are excluded
from the commit. Historical reports and experiment results were preserved.

Full-epoch CLI execution and production MLflow artifact persistence were not
exercised, because the owner reserved training for their tmux session. The
launcher/evaluator were checked with installed Chimera APIs and synthetic
interruption/evaluation tests. Upstream leakage, clinical CARE observation masks
and lexical text shortcuts remain limitations, not verification passes.
