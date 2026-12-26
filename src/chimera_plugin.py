"""Register the active CAREWSM components with Chimera-ML."""

import importlib


def register() -> None:
    """Import the modules with explicit Chimera-ML registry decorators."""
    for module in (
        "audio.callbacks.carewsm_feature_extraction_callback",
        "audio.data.carewsm_audio_datamodule",
        "audio.models.carewsm_gated_audio_model",
        "fusion.data.carewsm_fusion_datamodule",
        "fusion.models.carewsm_graf_model",
        "fusion.models.carewsm_prototype_augmented_graf_model",
        "fusion.models.carewsm_prototype_residual_fusion_model",
        "fusion.models.carewsm_affine_prototype_residual_fusion_model",
        "fusion.models.carewsm_shared_prototype_residual_fusion_model",
        "fusion.models.carewsm_directional_cross_task_prototype_residual_fusion_model",
        "fusion.models.carewsm_multi_prototype_residual_fusion_model",
        "common.loss.carewsm_corpus_aware_multitask_bce_loss",
        "common.loss.carewsm_multitask_balancing_loss",
        "common.loss.carewsm_participant_balanced_multitask_bce_loss",
        "common.loss.carewsm_regularized_participant_balanced_multitask_bce_loss",
        "common.loss.carewsm_weighted_multitask_bce_loss",
        "common.metrics.carewsm_masked_multitask_classification_metric",
        "common.callbacks.carewsm_multitask_balancing_callback",
        "common.callbacks.carewsm_summary_callback",
        "common.callbacks.carewsm_validation_monitor_callback",
    ):
        importlib.import_module(module)
