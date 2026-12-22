"""Masked weighted task objectives and two-task gradient balancing."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

import numpy as np
import torch

from common.carewsm_split_metadata import training_positive_weights
from scipy.optimize import minimize, minimize_scalar
from torch.nn import functional as F

from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import LOSSES
from chimera_ml.core.types import ModelOutput
from chimera_ml.losses.base import BaseLoss

EPS = 1.0e-8
METHODS = {
    "equal",
    "stch",
    "progress",
    "ra_stch",
    "pcgrad",
    "cagrad",
    "gradnorm",
    "dbmtl",
}


def flatten_gradients(values: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.cat([value.detach().reshape(-1) for value in values])


def gradient_cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    norm = left.norm() * right.norm()
    if float(norm) <= EPS:
        return None

    value = torch.dot(left, right) / norm
    return float(torch.clamp(value, -1.0, 1.0).item())


class CAREWSMMultitaskBalancingLoss(BaseLoss):
    """Observed-label weighted BCE with WSM-inspired balancing controllers."""

    def __init__(
        self,
        method: str,
        parkinson_pos_weight: float,
        depression_pos_weight: float = 1.0,
        tau: float = 0.1,
        progress_temperature: float = 0.25,
        progress_reference_depression: float = 0.5,
        progress_reference_parkinson: float = 0.5,
        controller_ema: float = 0.8,
        grad_ema: float = 0.9,
        weight_min: float = 0.2,
        weight_max: float = 0.8,
        calpha: float = 0.5,
        gradnorm_alpha: float = 1.5,
        gradnorm_weight_lr: float = 0.025,
        db_beta: float = 0.9,
        db_beta_sigma: float = 0.0,
    ) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}")

        if parkinson_pos_weight <= 0 or not math.isfinite(parkinson_pos_weight):
            raise ValueError("parkinson_pos_weight must be finite and positive")

        if tau <= 0 or progress_temperature <= 0:
            raise ValueError("tau and progress_temperature must be positive")

        self.method = method
        if depression_pos_weight <= 0 or not math.isfinite(depression_pos_weight):
            raise ValueError("depression_pos_weight must be finite and positive")

        self.parkinson_pos_weight = float(parkinson_pos_weight)
        self.depression_pos_weight = float(depression_pos_weight)
        self.tau = float(tau)
        self.progress_temperature = float(progress_temperature)
        self.references = (
            float(progress_reference_depression),
            float(progress_reference_parkinson),
        )
        self.controller_ema = float(controller_ema)
        self.grad_ema = float(grad_ema)
        self.weight_min = float(weight_min)
        self.weight_max = float(weight_max)
        if not 0.0 <= self.controller_ema < 1.0 or not 0.0 <= self.grad_ema < 1.0:
            raise ValueError("EMA values must be in [0, 1)")

        if not 0.0 <= self.weight_min <= self.weight_max <= 1.0:
            raise ValueError("weight bounds must satisfy 0 <= min <= max <= 1")

        self.calpha = float(calpha)
        self.gradnorm_alpha = float(gradnorm_alpha)
        self.gradnorm_weight_lr = float(gradnorm_weight_lr)
        self.db_beta = float(db_beta)
        self.db_beta_sigma = float(db_beta_sigma)
        self.weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
        self.last_progress = [0.0, 0.0]
        self.last_scores = [float("nan"), float("nan")]
        self.grad_norm_ema: list[float | None] = [None, None]
        self.grad_cos_ema: float | None = None
        self._parameters: list[torch.Tensor] | None = None
        self._shared: list[int] = []
        self._private_d: list[int] = []
        self._private_p: list[int] = []
        self._gradnorm_weights: torch.nn.Parameter | None = None
        self._gradnorm_optimizer: torch.optim.Adam | None = None
        self._initial_losses: torch.Tensor | None = None
        self._db_buffer: torch.Tensor | None = None
        self._db_step = 0
        self._epoch_stats: defaultdict[str, list[float]] = defaultdict(list)

    def bind_model(self, model: Any) -> None:
        """Bind shared and task-private parameters before the first training batch."""
        parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        self._parameters = [parameter for _, parameter in parameters]
        self._shared = []
        self._private_d = []
        self._private_p = []
        gated_audio = hasattr(model, "normalizations")
        shared_prefixes = (
            ("normalizations.", "projections.", "gates.")
            if gated_audio
            else ("projections.", "attention.", "norm.")
        )
        for index, (name, _) in enumerate(parameters):
            if name.startswith(shared_prefixes):
                self._shared.append(index)
            elif name.startswith(
                ("heads.depression.", "queries.0", "delta_heads.0", "gates.0")
            ):
                self._private_d.append(index)
            elif name.startswith(
                ("heads.parkinson.", "queries.1", "delta_heads.1", "gates.1")
            ):
                self._private_p.append(index)
            else:
                raise ValueError(f"Unclassified multitask parameter {name}.")

        if not self._shared or not self._private_d or not self._private_p:
            raise ValueError(
                "Incomplete multitask parameter ownership: "
                f"shared={len(self._shared)}, depression={len(self._private_d)}, "
                f"parkinson={len(self._private_p)}"
            )

    @property
    def ownership_counts(self) -> dict[str, int]:
        return {
            "shared": len(self._shared),
            "depression": len(self._private_d),
            "parkinson": len(self._private_p),
        }

    def reset_epoch_diagnostics(self) -> None:
        self._epoch_stats = defaultdict(list)

    def record_diagnostics(self, **values: float | None) -> None:
        for key, value in values.items():
            if value is not None and math.isfinite(float(value)):
                self._epoch_stats[key].append(float(value))

    def epoch_diagnostics(self) -> dict[str, float]:
        return {
            f"mtl/{key}": sum(values) / len(values)
            for key, values in self._epoch_stats.items()
            if values
        }

    def task_gradients(self, objective: torch.Tensor, task: int) -> list[torch.Tensor]:
        if self._parameters is None:
            raise RuntimeError("loss must be bound to a model before training")

        raw = torch.autograd.grad(
            objective, self._parameters, retain_graph=True, allow_unused=True
        )
        result = []
        for index, gradient in enumerate(raw):
            value = (
                torch.zeros_like(self._parameters[index])
                if gradient is None
                else gradient
            )
            if index in self._private_d and task == 1:
                value = torch.zeros_like(value)

            if index in self._private_p and task == 0:
                value = torch.zeros_like(value)

            result.append(value)

        return result

    def __call__(self, output: ModelOutput, batch: Batch) -> torch.Tensor:
        logits = output.preds
        observed = batch.masks["observed_targets"].to(
            device=logits.device, dtype=torch.bool
        )
        targets = batch.targets.to(device=logits.device, dtype=logits.dtype)
        objectives: list[torch.Tensor] = []
        active: list[bool] = []
        weights = torch.tensor(
            [self.depression_pos_weight, self.parkinson_pos_weight],
            device=logits.device,
            dtype=logits.dtype,
        )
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

        if active == [True, False]:
            return objectives[0]

        if active == [False, True]:
            return objectives[1]

        if not any(active):
            return output.preds.sum() * 0.0

        self.record_diagnostics(
            task_loss_depression=float(objectives[0].detach().item()),
            task_loss_parkinson=float(objectives[1].detach().item()),
        )
        if self.method == "equal":
            self.record_diagnostics(
                scalar_weight_depression=0.5, scalar_weight_parkinson=0.5
            )
            return 0.5 * (objectives[0] + objectives[1])

        if self.method == "stch":
            self.record_diagnostics(
                scalar_weight_depression=0.5, scalar_weight_parkinson=0.5
            )
            return self.tau * torch.logsumexp(
                torch.stack(
                    (0.5 * objectives[0] / self.tau, 0.5 * objectives[1] / self.tau)
                ),
                dim=0,
            )

        if not output.preds.requires_grad:
            return 0.5 * (objectives[0] + objectives[1])

        if self.method in {"progress", "ra_stch"}:
            weights = self.weights.to(
                device=output.preds.device, dtype=output.preds.dtype
            )
            if self.method == "progress":
                self.record_diagnostics(
                    scalar_weight_depression=float(weights[0].item()),
                    scalar_weight_parkinson=float(weights[1].item()),
                )
                return (weights * torch.stack(objectives)).sum()

            if self._parameters is None:
                raise RuntimeError("loss must be bound to a model before RA-STCH")

            grad_d = self.task_gradients(objectives[0], 0)
            grad_p = self.task_gradients(objectives[1], 1)
            shared_d = flatten_gradients(grad_d[index] for index in self._shared)
            shared_p = flatten_gradients(grad_p[index] for index in self._shared)
            norm_values = (float(shared_d.norm().item()), float(shared_p.norm().item()))
            cosine = gradient_cosine(shared_d, shared_p)
            for task, value in enumerate(norm_values):
                previous = self.grad_norm_ema[task]
                self.grad_norm_ema[task] = (
                    value
                    if previous is None
                    else self.grad_ema * previous + (1.0 - self.grad_ema) * value
                )

            if cosine is not None:
                self.grad_cos_ema = (
                    cosine
                    if self.grad_cos_ema is None
                    else self.grad_ema * self.grad_cos_ema
                    + (1.0 - self.grad_ema) * cosine
                )

            self.record_diagnostics(
                gradient_norm_depression=norm_values[0],
                gradient_norm_parkinson=norm_values[1],
                gradient_cosine=cosine,
                gradient_norm_ema_depression=self.grad_norm_ema[0],
                gradient_norm_ema_parkinson=self.grad_norm_ema[1],
                gradient_cosine_ema=self.grad_cos_ema,
            )
            self.record_diagnostics(
                scalar_weight_depression=float(weights[0].item()),
                scalar_weight_parkinson=float(weights[1].item()),
            )
            return self.tau * torch.logsumexp(
                weights * torch.stack(objectives) / self.tau, dim=0
            )

        if self._parameters is None:
            raise RuntimeError("loss must be bound to a model before gradient MTL")

        if self.method == "dbmtl":
            self._db_step += 1
            grad_d = self.task_gradients(torch.log(objectives[0] + EPS), 0)
            grad_p = self.task_gradients(torch.log(objectives[1] + EPS), 1)
        else:
            grad_d = self.task_gradients(objectives[0], 0)
            grad_p = self.task_gradients(objectives[1], 1)

        shared_d = flatten_gradients(grad_d[index] for index in self._shared)
        shared_p = flatten_gradients(grad_p[index] for index in self._shared)
        if self.method == "dbmtl":
            current = torch.stack((shared_d, shared_p))
            previous = (
                torch.zeros_like(current)
                if self._db_buffer is None
                else self._db_buffer
            )
            decay = self.db_beta / (float(self._db_step) ** self.db_beta_sigma)
            self._db_buffer = current + decay * (previous - current)
            norms = self._db_buffer.norm(dim=1)
            scale = norms.max() / (norms + EPS)
            shared = (scale[:, None] * self._db_buffer).sum(dim=0)
            combined = self.combine_from_shared(grad_d, grad_p, shared)
            self.record_diagnostics(
                dbmtl_norm_depression=float(shared_d.norm().item()),
                dbmtl_norm_parkinson=float(shared_p.norm().item()),
                dbmtl_cosine=gradient_cosine(shared_d, shared_p),
            )
        elif self.method == "gradnorm":
            reference = objectives[0]
            if self._gradnorm_weights is None:
                self._gradnorm_weights = torch.nn.Parameter(
                    torch.ones(2, device=reference.device, dtype=reference.dtype)
                )
                self._gradnorm_optimizer = torch.optim.Adam(
                    [self._gradnorm_weights], lr=self.gradnorm_weight_lr
                )

            assert (
                self._gradnorm_optimizer is not None
                and self._gradnorm_weights is not None
            )
            weights_before = self._gradnorm_weights.detach().clone()
            losses = torch.stack([objective.detach() for objective in objectives])
            norms = torch.stack([shared_d.norm(), shared_p.norm()]).detach()
            if self._initial_losses is None:
                self._initial_losses = losses.clone()
            else:
                rates = losses / self._initial_losses.clamp_min(EPS)
                rates = rates / rates.mean().clamp_min(EPS)
                scaled = self._gradnorm_weights * norms
                target = (scaled.mean() * rates.pow(self.gradnorm_alpha)).detach()
                auxiliary = (scaled - target).abs().sum()
                self._gradnorm_optimizer.zero_grad(set_to_none=True)
                auxiliary.backward()
                self._gradnorm_optimizer.step()
                with torch.no_grad():
                    self._gradnorm_weights.clamp_(min=EPS)
                    self._gradnorm_weights.mul_(
                        2.0 / self._gradnorm_weights.sum().clamp_min(EPS)
                    )

            self.record_diagnostics(
                weight_depression=float(weights_before[0].item()),
                weight_parkinson=float(weights_before[1].item()),
                gradient_norm_depression=float(norms[0].item()),
                gradient_norm_parkinson=float(norms[1].item()),
            )
            combined = [
                weights_before[0] * depression + weights_before[1] * parkinson
                for depression, parkinson in zip(grad_d, grad_p, strict=True)
            ]
        else:
            pre_cosine = gradient_cosine(shared_d, shared_p)
            self.record_diagnostics(
                pre_cosine=pre_cosine,
                conflict=float(pre_cosine is not None and pre_cosine < 0.0),
            )
            if self.method == "pcgrad":
                transformed_d = shared_d
                transformed_p = shared_p
                dot = torch.dot(shared_d, shared_p)
                if float(dot) < 0.0:
                    transformed_d = shared_d - dot * shared_p / (
                        shared_p.square().sum() + EPS
                    )
                    transformed_p = shared_p - dot * shared_d / (
                        shared_d.square().sum() + EPS
                    )

                shared = 0.5 * (transformed_d + transformed_p)
                self.record_diagnostics(
                    post_cosine=gradient_cosine(transformed_d, transformed_p)
                )
            else:
                gradients = torch.stack((shared_d, shared_p))
                gram = (gradients @ gradients.T).detach().double().cpu().numpy()
                gram = 0.5 * (gram + gram.T)
                gram_scale = max(1.0, float(np.max(np.abs(gram))))
                gram += np.eye(2, dtype=np.float64) * (1.0e-12 * gram_scale)
                start = np.full(2, 0.5, dtype=np.float64)
                constant = (
                    self.calpha * float(np.sqrt(max(float(gram.mean()), 0.0) + EPS))
                    + EPS
                )

                def objective(weights: np.ndarray) -> float:
                    linear = weights.reshape(1, -1) @ gram @ start.reshape(-1, 1)
                    quadratic = weights.reshape(1, -1) @ gram @ weights.reshape(-1, 1)
                    return float(
                        linear.item()
                        + constant * np.sqrt(max(float(quadratic.item()), 0.0) + EPS)
                    )

                result = minimize(
                    objective,
                    start,
                    bounds=((0.0, 1.0), (0.0, 1.0)),
                    constraints={
                        "type": "eq",
                        "fun": lambda weights: 1.0 - weights.sum(),
                    },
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

                    solution = np.array(
                        [fallback.x, 1.0 - fallback.x], dtype=np.float64
                    )

                weights = torch.as_tensor(
                    solution, device=gradients.device, dtype=gradients.dtype
                )
                weighted_gradient = (gradients * weights[:, None]).sum(dim=0)
                scale = constant / (weighted_gradient.norm().item() + EPS)
                shared = (gradients.mean(dim=0) + scale * weighted_gradient) / (
                    1.0 + self.calpha**2
                )
                self.record_diagnostics(
                    cagrad_weight_depression=float(solution[0]),
                    cagrad_weight_parkinson=float(solution[1]),
                    cagrad_adjustment=float(
                        (shared - 0.5 * (shared_d + shared_p)).norm().item()
                    ),
                )

            combined = self.combine_from_shared(grad_d, grad_p, shared)

        self.record_diagnostics(
            parameter_tensors_shared=float(len(self._shared)),
            parameter_tensors_depression_only=float(len(self._private_d)),
            parameter_tensors_parkinson_only=float(len(self._private_p)),
        )

        class GradientInjection(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx: Any, scalar: torch.Tensor, *params: torch.Tensor
            ) -> torch.Tensor:
                del params
                ctx.gradients = combined
                return scalar.detach()

            @staticmethod
            def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[None, ...]:
                return (None, *(grad_output * gradient for gradient in ctx.gradients))

        return GradientInjection.apply(
            0.5 * (objectives[0] + objectives[1]), *self._parameters
        )

    def combine_from_shared(
        self,
        grad_d: list[torch.Tensor],
        grad_p: list[torch.Tensor],
        shared: torch.Tensor,
    ) -> list[torch.Tensor]:
        assert self._parameters is not None
        result = []
        offset = 0
        for index in range(len(self._parameters)):
            if index in self._shared:
                width = grad_d[index].numel()
                result.append(shared[offset : offset + width].reshape_as(grad_d[index]))
                offset += width
            elif index in self._private_d:
                result.append(grad_d[index])
            else:
                result.append(grad_p[index])

        return result

    def update_controller(
        self, depression_score: float, parkinson_score: float
    ) -> None:
        scores = (float(depression_score), float(parkinson_score))
        self.last_scores = list(scores)
        progress = torch.tensor(
            [
                max(-1.0, min(1.0, (score - reference) / (1.0 - reference + EPS)))
                for score, reference in zip(scores, self.references, strict=True)
            ],
            dtype=torch.float64,
        )
        self.last_progress = [float(value) for value in progress]
        if self.method not in {"progress", "ra_stch"}:
            return

        raw = torch.exp(-progress / self.progress_temperature)
        if self.method == "ra_stch":
            norms = torch.tensor(
                [value if value is not None else 1.0 for value in self.grad_norm_ema],
                dtype=torch.float64,
            )
            mean_norm = norms.mean()
            cosine = self.grad_cos_ema if self.grad_cos_ema is not None else 0.0
            exponent = 1.0 + max(0.0, -cosine)
            raw = raw * (mean_norm / (norms + EPS)).clamp(0.5, 2.0).pow(exponent)
            # CAREWSM has no pseudo-label reliability signal; the declared
            # neutral reliability factor is therefore one for both tasks.

        bounded = raw / raw.sum().clamp_min(EPS)
        bounded = bounded.clamp(self.weight_min, self.weight_max)
        bounded = bounded / bounded.sum().clamp_min(EPS)
        if self.method == "progress":
            self.weights = bounded
        else:
            self.weights = (
                self.controller_ema * self.weights
                + (1.0 - self.controller_ema) * bounded
            )
            self.weights = self.weights.clamp(self.weight_min, self.weight_max)
            self.weights = self.weights / self.weights.sum().clamp_min(EPS)

        self.record_diagnostics(
            controller_weight_depression=float(self.weights[0]),
            controller_weight_parkinson=float(self.weights[1]),
        )


@LOSSES.register("carewsm_multitask_balancing_loss")
def carewsm_multitask_balancing_loss(
    context: Any | None = None, **params: Any
) -> CAREWSMMultitaskBalancingLoss:
    """Build the configured task-balancing strategy."""
    weighted_tasks = params.pop("weighted_tasks", [])
    weights = training_positive_weights(context, weighted_tasks)
    return CAREWSMMultitaskBalancingLoss(**weights, **params)
