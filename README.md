# CAREWSM

CAREWSM predicts Depression and Parkinson labels jointly from CARE and WSM recordings. The publication configurations use gated native audio features or Gated Residual Attention Fusion (GRAF) over saved unimodal embeddings and logits.

## Installation

Use Python 3.12. The publication runtime uses PyTorch 2.11.0 with CUDA 12.8, Chimera-ML 0.3.0 and MLflow 2.22.5.

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -e .
```

The configurations reference CARE at `/media/maxim/Databases/CARE` and WSM at `/media/maxim/Databases/WSM_NEW`. They use the corpora's fixed, participant-grouped folds, frozen TRAIN-derived class weights, and external feature files. Place the audited audio availability CSV at `configs/manifests/sample_feature_availability.csv` and the frozen fusion cohort CSV at `configs/manifests/fusion_publication_cohort.csv`. These local runtime inputs contain cohort metadata and are excluded from Git. Existing upstream fit and selection provenance is unresolved. Some configurations share historical TEST sets.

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

Chimera can build the multitask balancing loss with `method` set to `equal`, `stch`, `progress`, `ra_stch`, `gradnorm`, `pcgrad`, `cagrad` or `dbmtl`. When configuring GRAF with this loss, include `carewsm_multitask_balancing_callback` to bind parameter groups and update validation-driven controllers.

## Execution

```bash
scripts/run_experiment.sh train configs/audio/deep_gated_fold0.yaml
scripts/run_cross_validation.sh configs/audio/deep_gated
PYTHONPATH=src .venv/bin/python scripts/fusion/migrate_graf_checkpoint.py configs/fusion/video_v4_text_t9_video_anchor_fold0.yaml /path/to/selected.pt /path/to/source_keyed.pt
scripts/run_experiment.sh eval configs/fusion/video_v4_text_t9_video_anchor_fold0.yaml /path/to/source_keyed.pt
```

The launcher calls Chimera-ML from the repository root. Training uses joint TRAIN, separate CARE and WSM validation loaders, and the original validation mean Macro Recall monitor for checkpoint selection. Evaluation uses the configured loaders, including separate CARE and WSM TEST populations.

Audio and fusion each use a shared tracking database at `logs/<subsystem>/mlflow.db` and an artifact store at `logs/<subsystem>/artifacts/`. From the repository root, use `.venv/bin/mlflow ui --backend-store-uri sqlite:///logs/fusion/mlflow.db --default-artifact-root "$PWD/logs/fusion/artifacts"` or replace `fusion` with `audio`. Migrated publication runs preserve their historical config, metrics, and checkpoint identity alongside the checkpoint. The MLflow metric `publication/test_overall_uar` records the archived checkpoint result for comparisons across series.

## Feature preparation and export

Use the historical per-source availability audit to materialize the private publication cohort once.

```bash
.venv/bin/python scripts/fusion/prepare_publication_cohort.py logs_old/logs/fusion/advanced/audit/availability.csv configs/manifests/fusion_publication_cohort.csv
scripts/audio/run_audio_feature_extraction.sh configs/audio_feature_extraction/deep_phonological_gated_fold0.yaml /path/to/selected_audio_checkpoint.pt
PYTHONPATH=src .venv/bin/python scripts/audio/audit_audio_artifacts.py configs/audio_feature_extraction/deep_phonological_gated_fold0.yaml
```

The audio exporter uses historical source identities `audio_id1`, `audio_id2`, and `audio_id4`. Its checkpoint forward pass exports the shared, Depression, and Parkinson embeddings, the two logits, and their probabilities. It skips existing artifacts. Use `--include-test` only for an authorized TEST extraction.

The raw descriptor scripts in `care_scripts/audio_descriptors/` consume registered WAVs and existing diarization turn metadata. Their optional backends include matching TorchAudio, Transformers and Hugging Face Hub for speech models, openSMILE for eGeMAPS, DisVoice and librosa for phonation and articulation, TensorFlow and TensorFlow Hub for TRILLsson, and TextGrid for turn metadata. Install the backends needed by the selected extractor before running it. The frozen MantisV2 eGeMAPS extractor also requires the original Mantis package and matching checkpoint. Video and text source checkpoints and their original extraction recipes are external inputs whose provenance remains unresolved.

## Fusion input contract

```yaml
data:
  name: carewsm_fusion_datamodule
  params:
    modalities: [video_4, text_id9, audio_id2]
model:
  name: carewsm_graf_model
  params:
    feature_dimensions: {video_4: 128, text_id9: 64}
    anchor_modality: audio_id2
```

The cohort CSV fixes sample membership independently of `modalities`. Each source has `<source>_features` and `<source>_logits` inputs. Batches carry `observed_targets`, `target_mask`, source presence masks, and source feature valid and padding masks. GRAF owns the attention and anchor selection. The migration command writes a distinct model-only checkpoint with source-keyed projections and separate task queries. The historical checkpoint and its optimizer state stay in the original file.
