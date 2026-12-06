"""MTL001 adaptation of the corrected eight-method Stage-G loss suite."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from chimera_ml.core.registry import LOSSES
from scipy.optimize import minimize, minimize_scalar
from torch.nn import functional as F

from audio.loss.carewsm_stageg_mtl_loss import (
    EPS,
    CAREWSMStageGMTLLoss,
    _cosine,
    _flat,
)


def _cagrad_two_stable(
    depression: torch.Tensor,
    parkinson: torch.Tensor,
    calpha: float,
) -> tuple[torch.Tensor, np.ndarray]:
    """Solve CAGrad, including a one-dimensional degenerate-simplex fallback."""
    gradients = torch.stack((depression, parkinson))
    gram = (gradients @ gradients.T).detach().double().cpu().numpy()
    gram = 0.5 * (gram + gram.T)
    gram_scale = max(1.0, float(np.max(np.abs(gram))))
    gram += np.eye(2, dtype=np.float64) * (1.0e-12 * gram_scale)
    start = np.full(2, 0.5, dtype=np.float64)
    constant = calpha * float(np.sqrt(max(float(gram.mean()), 0.0) + EPS)) + EPS

    def objective(weights: np.ndarray) -> float:
        linear = weights.reshape(1, -1) @ gram @ start.reshape(-1, 1)
        quadratic = weights.reshape(1, -1) @ gram @ weights.reshape(-1, 1)
        return float(
            linear.item() + constant * np.sqrt(max(float(quadratic.item()), 0.0) + EPS)
        )

    result = minimize(
        objective,
        start,
        bounds=((0.0, 1.0), (0.0, 1.0)),
        constraints={"type": "eq", "fun": lambda weights: 1.0 - weights.sum()},
        method="SLSQP",
        options={"ftol": 1.0e-12, "maxiter": 100},
    )
    if result.success and np.all(np.isfinite(result.x)):
        solution = result.x.copy()
    else:
        # With two tasks the same simplex is exactly x in [0, 1]. This avoids
        # SLSQP's singular-LSQ failure without changing the CAGrad objective.
        fallback = minimize_scalar(
            lambda x: objective(np.array([x, 1.0 - x], dtype=np.float64)),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1.0e-12, "maxiter": 200},
        )
        if not fallback.success or not np.isfinite(fallback.x):
            raise RuntimeError(
                "CAGrad simplex solve failed: "
                f"{result.message}; fallback failed: {fallback.message}"
            )
        solution = np.array([fallback.x, 1.0 - fallback.x], dtype=np.float64)

    weights = torch.as_tensor(solution, device=gradients.device, dtype=gradients.dtype)
    combined = (gradients * weights[:, None]).sum(dim=0)
    lam = constant / (combined.norm().item() + EPS)
    combined = (gradients.mean(dim=0) + lam * combined) / (1.0 + calpha**2)
    return combined, solution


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

    def _combine_gradients(
        self,
        grad_d: list[torch.Tensor],
        grad_p: list[torch.Tensor],
        objectives: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        if self.method != "cagrad":
            return super()._combine_gradients(grad_d, grad_p, objectives)

        assert self._parameters is not None
        shared_d = _flat(grad_d[index] for index in self._shared)
        shared_p = _flat(grad_p[index] for index in self._shared)
        pre_cosine = _cosine(shared_d, shared_p)
        self._record(
            pre_cosine=pre_cosine,
            conflict=float(pre_cosine is not None and pre_cosine < 0.0),
        )
        shared, weights = _cagrad_two_stable(shared_d, shared_p, self.calpha)
        self._record(
            cagrad_weight_depression=float(weights[0]),
            cagrad_weight_parkinson=float(weights[1]),
            cagrad_adjustment=float(
                (shared - 0.5 * (shared_d + shared_p)).norm().item()
            ),
        )

        result = []
        offset = 0
        shared_indices = set(self._shared)
        depression_indices = set(self._private_d)
        for index, (depression, parkinson) in enumerate(
            zip(grad_d, grad_p, strict=True)
        ):
            if index in shared_indices:
                width = depression.numel()
                result.append(shared[offset : offset + width].reshape_as(depression))
                offset += width
            elif index in depression_indices:
                result.append(depression)
            else:
                result.append(parkinson)
        return result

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
