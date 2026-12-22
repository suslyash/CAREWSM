"""Register the active CAREWSM components with Chimera-ML."""

import importlib


def register() -> None:
    """Import the modules with explicit Chimera-ML registry decorators."""
    for module in (
        "audio.callbacks.carewsm_feature_extraction_callback",
        "audio.data.carewsm_audio_datamodule",
        "audio.callbacks.carewsm_feature_extraction_callback",
        "audio.models.carewsm_gated_audio_model",
        "fusion.data.carewsm_fusion_datamodule",
        "fusion.models.carewsm_graf_model",
        "fusion.callbacks.carewsm_initial_validation_callback",
        "common.loss.carewsm_multitask_balancing_loss",
        "common.loss.carewsm_weighted_multitask_bce_loss",
        "common.metrics.carewsm_masked_multitask_classification_metric",
        "common.callbacks.carewsm_multitask_balancing_callback",
        "common.callbacks.carewsm_summary_callback",
        "common.callbacks.carewsm_validation_monitor_callback",
    ):
        importlib.import_module(module)
