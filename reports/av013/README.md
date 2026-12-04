# AV-013

This directory contains the frozen validation selection, final TEST evidence,
text permutation diagnostic, cohort ledger and fold-level results for AV-013.

Run configuration generation with:

```bash
.venv/bin/python scripts/fusion/av013_study.py generate
```

Run the fixed 30-fold matrix with:

```bash
.venv/bin/python scripts/fusion/av013_study.py run
```

Selection and final TEST are separate:

```bash
.venv/bin/python scripts/fusion/collect_av013.py validate
.venv/bin/python scripts/fusion/collect_av013.py final-test
```
