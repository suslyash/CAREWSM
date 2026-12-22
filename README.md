# CAREWSM

CAREWSM predicts Depression and Parkinson labels jointly from CARE and WSM recordings. The publication configurations use gated native audio features or Gated Residual Attention Fusion (GRAF) over saved unimodal embeddings and logits.

## Installation

Use Python 3.12. The publication runtime uses PyTorch 2.11.0 with CUDA 12.8, Chimera-ML 0.3.0 and MLflow 2.22.5.

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -e .
```

The configurations reference CARE at `/media/maxim/Databases/CARE` and WSM at `/media/maxim/Databases/WSM_NEW`. They use the corpora's fixed, participant-grouped folds, frozen TRAIN-derived class weights, and external feature files. Place the audited audio availability CSV at `configs/manifests/sample_feature_availability.csv` and the gzip-compressed fusion availability CSV at `configs/manifests/fusion_availability.csv.gz`. These local runtime inputs contain cohort metadata and are excluded from Git. Existing upstream fit and selection provenance is unresolved. Some configurations share historical TEST sets.

## Configurations

Each configuration has five YAML files suffixed `_fold0.yaml` through `_fold4.yaml`.

| Directory | Configuration prefix | Inputs |
| --- | --- | --- |
| `configs/audio/` | `deep_gated` | Deep audio features |
| `configs/audio/` | `deep_phonological_gated` | Deep and phonological features |
| `configs/audio/` | `deep_egemaps_gated` | Deep and eGeMAPS features |
| `configs/audio/` | `deep_egemaps_phonological_articulatory_gated` | Deep, eGeMAPS, phonological and articulatory features |
| `configs/fusion/` | `audio_a2_video_v4_audio_anchor` | A2 and V4, anchored on A2 logits |
| `configs/fusion/` | `audio_a2_text_t9_audio_anchor` | A2 and T9, anchored on A2 logits |
| `configs/fusion/` | `video_v4_text_t9_video_anchor` | V4 and T9, anchored on V4 logits |
| `configs/fusion/` | `audio_a2_video_v4_text_t10_audio_anchor` | A2, V4 and T10, anchored on A2 logits |
| `configs/fusion/` | `video_v4_text_t9_audio_a2_anchor` | V4 and T9, anchored on A2 logits |
| `configs/fusion/` | `video_v4_text_t10_audio_a2_anchor` | V4 and T10, anchored on A2 logits |

Audio pools each family independently before gating. GRAF projects the configured feature tokens, applies two disease-specific attention queries, and adds a gated residual to the configured anchor's logits. The Dataset supplies `<modality>_features` shaped `[batch, time, channels]` and, for saved fusion sources, `<modality>_logits` shaped `[batch, 2]`. Logits and observed-target masks use Depression, then Parkinson order.

Chimera can build the multitask balancing loss with `method` set to `equal`, `stch`, `progress`, `ra_stch`, `gradnorm`, `pcgrad`, `cagrad` or `dbmtl`. When configuring GRAF with this loss, set `model.params.separate_task_queries: true` and include `carewsm_multitask_balancing_callback` to bind parameter groups and update validation-driven controllers.

## Execution

```bash
scripts/run_experiment.sh train configs/audio/deep_gated_fold0.yaml
scripts/run_experiment.sh eval configs/fusion/video_v4_text_t9_video_anchor_fold0.yaml /path/to/selected.pt
```

The launcher calls Chimera-ML from the repository root. Training uses joint TRAIN, separate CARE and WSM validation loaders, and the original validation mean Macro Recall monitor for checkpoint selection. Evaluation uses the configured loaders, including separate CARE and WSM TEST populations.

Audio and fusion each use a shared tracking database at `logs/<subsystem>/mlflow.db` and an artifact store at `logs/<subsystem>/artifacts/`. From the repository root, use `.venv/bin/mlflow ui --backend-store-uri sqlite:///logs/fusion/mlflow.db --default-artifact-root "$PWD/logs/fusion/artifacts"` or replace `fusion` with `audio`. Migrated publication runs preserve their historical config, metrics, and checkpoint identity alongside the checkpoint. The MLflow metric `publication/test_overall_uar` records the archived checkpoint result for comparisons across series.
