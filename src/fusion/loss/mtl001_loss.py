"""MTL001 adaptation of the corrected eight-method Stage-G loss suite."""

from __future__ import annotations

from typing import Any

import torch
from chimera_ml.core.registry import LOSSES
from torch.nn import functional as F

from audio.loss.carewsm_stageg_mtl_loss import CAREWSMStageGMTLLoss


class CAREWSMMTL001Loss(CAREWSMStageGMTLLoss):
    """Apply the historical controllers to weighted multimodal task losses."""

    def __init__(
        self,
        method: str,
        depression_pos_weight: float,
        parkinson_pos_weight: float,
        **params: Any,
    ) -> None:
        super().__init__(
            method=method,
            parkinson_pos_weight=parkinson_pos_weight,
            **params,
        )
        self.depression_pos_weight = float(depression_pos_weight)
        self._private_d_names: set[str] = set()
        self._private_p_names: set[str] = set()

    def bind_model(self, model: Any) -> None:
        parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        self._parameters = [parameter for _, parameter in parameters]
        self._shared = []
        self._private_d = []
        self._private_p = []
        self._private_d_names = set()
        self._private_p_names = set()
        for index, (name, _parameter) in enumerate(parameters):
            if name.startswith(("projections.", "attention.", "norm.")):
                self._shared.append(index)
            elif name.startswith(("queries.0", "delta_heads.0", "gates.0")):
                self._private_d.append(index)
                self._private_d_names.add(name)
            elif name.startswith(("queries.1", "delta_heads.1", "gates.1")):
                self._private_p.append(index)
                self._private_p_names.add(name)
            else:
                raise ValueError(f"unclassified MTL001 parameter: {name}")
        if not self._shared or not self._private_d or not self._private_p:
            raise ValueError(
                "incomplete MTL001 ownership: "
                f"shared={len(self._shared)}, depression={len(self._private_d)}, "
                f"parkinson={len(self._private_p)}"
            )

    @property
    def ownership_elements(self) -> dict[str, int]:
        if self._parameters is None:
            return {"shared": 0, "depression": 0, "parkinson": 0, "total": 0}
        shared = sum(self._parameters[index].numel() for index in self._shared)
        depression = sum(
            self._parameters[index].numel() for index in self._private_d
        )
        parkinson = sum(
            self._parameters[index].numel() for index in self._private_p
        )
        return {
            "shared": shared,
            "depression": depression,
            "parkinson": parkinson,
            "total": shared + depression + parkinson,
        }

    def _components(
        self, output: Any, batch: Any
    ) -> tuple[list[torch.Tensor], list[bool]]:
        logits = output.preds
        observed = self._observed(batch).to(device=logits.device, dtype=torch.bool)
        targets = batch.targets.to(device=logits.device, dtype=logits.dtype)
        weights = torch.tensor(
            [self.depression_pos_weight, self.pos_weight],
            device=logits.device,
            dtype=logits.dtype,
        )
        objectives = []
        active = []
        for task in range(2):
            mask = observed[:, task]
            active.append(bool(mask.any()))
            if active[-1]:
                objectives.append(
                    F.binary_cross_entropy_with_logits(
                        logits[mask, task],
                        targets[mask, task],
                        pos_weight=weights[task],
                    )
                )
            else:
                objectives.append(logits[:, task].sum() * 0.0)
        return objectives, active

    @staticmethod
    def _observed(batch: Any) -> torch.Tensor:
        observed = batch.get_masks("observed_targets")
        if observed is None:
            observed = batch.inputs.get("observed_targets")
        if observed is None and batch.meta is not None:
            observed = batch.meta.get("observed_targets")
            if observed is None and "sample_meta" in batch.meta:
                observed = torch.stack(
                    [item["observed_targets"] for item in batch.meta["sample_meta"]]
                )
        if observed is None:
            raise ValueError("Batch does not contain observed-target masks")
        return observed


@LOSSES.register("carewsm_mtl001")
def carewsm_mtl001(
    context: Any | None = None, **params: Any
) -> CAREWSMMTL001Loss:
    del context
    return CAREWSMMTL001Loss(**params)
