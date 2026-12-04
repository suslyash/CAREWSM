# AV-014 disease-specific audio-anchored fusion

This directory records the frozen AV-014 matrix and its validation-first workflow. The matrix contains F1–F7, five canonical folds each, for 35 runs. F4/F5/F7 are the anchored AVT candidates; F6 is the non-anchored control.

Generate and validate the matrix:

```bash
PYTHONPATH=src .venv/bin/python scripts/fusion/av014_study.py generate
PYTHONPATH=src .venv/bin/python scripts/fusion/av014_study.py validate-configs
```

Training is intentionally not launched by this handoff because the task requires explicit owner authorization for the 35 CUDA runs:

```bash
PYTHONPATH=src .venv/bin/python scripts/fusion/av014_study.py run
```

No TEST results or winner manifest are created before training and validation selection complete.
