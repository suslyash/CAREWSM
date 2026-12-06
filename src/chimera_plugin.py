"""CAREWSM registrations for the installed Chimera-ML registry."""

import importlib

_REGISTERED = False


def register() -> None:
    """Register CAREWSM components through the official Chimera-ML entrypoint."""
    global _REGISTERED
    if _REGISTERED:
        return
    modules = (
        "fusion.data.carewsm_trimodal_datamodule",
        "fusion.models.carewsm_trimodal_models",
        "fusion.models.carewsm_advanced_fusion_models",
        "fusion.models.av011_models",
        "fusion.models.av012_models",
        "fusion.models.feature_anchored_m2",
        "fusion.models.av013_models",
        "fusion.models.av015_models",
        "fusion.models.at012_control",
        "fusion.models.vt012_models",
        "fusion.models.av016_models",
        "fusion.models.logit_fusion",
        "audio.data.carewsm_audio_datamodule",
        "audio.models.carewsm_audio_models",
        "audio.models.carewsm_representation_pilot_models",
        "audio.models.carewsm_static_models",
        "audio.loss.carewsm_masked_bce_loss",
        "audio.loss.carewsm_weighted_bce_loss",
        "audio.loss.carewsm_batch01_losses",
        "audio.loss.carewsm_stageg_mtl_loss",
        "fusion.loss.mtl001_loss",
        "audio.metrics.carewsm_audio_metrics",
        "audio.callbacks.carewsm_summary_callback",
        "audio.callbacks.carewsm_feature_extraction_callback",
        "audio.callbacks.carewsm_validation_monitor_callback",
        "audio.callbacks.carewsm_stageg_mtl_callback",
        "audio.callbacks.av016_epoch0_callback",
    )
    for module in modules:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name != "mamba_ssm":
                raise
    _REGISTERED = True
