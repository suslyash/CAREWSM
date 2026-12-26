"""Residual fusion over aggregated multi-prototype similarities."""

from typing import Any

from chimera_ml.core.registry import MODELS

from fusion.models.carewsm_directional_cross_task_prototype_residual_fusion_model import (
    CAREWSMDirectionalCrossTaskPrototypeResidualFusionModel,
)


class CAREWSMMultiPrototypeResidualFusionModel(
    CAREWSMDirectionalCrossTaskPrototypeResidualFusionModel
):
    """Reuse independent and cross-task fusion with unchanged parameter counts."""

    def __init__(
        self, anchor_modality: str, prototype_modalities: list[str], fusion_mode: str
    ) -> None:
        if fusion_mode not in ("independent", "cross_task"):
            raise ValueError(
                "Multi-prototype fusion_mode must be 'independent' or 'cross_task'"
            )

        directional_mode = (
            "bidirectional" if fusion_mode == "cross_task" else fusion_mode
        )
        super().__init__(anchor_modality, prototype_modalities, directional_mode)


@MODELS.register("carewsm_multi_prototype_residual_fusion_model")
def carewsm_multi_prototype_residual_fusion_model(
    context: Any | None = None, **params: Any
) -> CAREWSMMultiPrototypeResidualFusionModel:
    """Build the configured multi-prototype residual model."""
    return CAREWSMMultiPrototypeResidualFusionModel(**params)
