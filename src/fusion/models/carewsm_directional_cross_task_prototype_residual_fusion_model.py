"""Directional residual fusion over fixed disease prototype scores."""

from typing import Any

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from torch import nn
from torch.nn import functional as F

from common.carewsm_split_metadata import CORPORA, TARGETS


class CAREWSMDirectionalCrossTaskPrototypeResidualFusionModel(BaseModel):
    """Learn independent corpus-task weights with optional cross-task inputs."""

    def __init__(
        self,
        anchor_modality: str,
        prototype_modalities: list[str],
        fusion_mode: str,
        missing_modalities: list[str] | None = None,
        ensemble_aggregation: str | None = None,
    ) -> None:
        super().__init__()
        cross_targets = {
            "independent": (),
            "pd_to_depression": (0,),
            "depression_to_pd": (1,),
            "bidirectional": (0, 1),
            "confidence_gated": (0, 1),
        }
        if fusion_mode not in cross_targets:
            raise ValueError(f"Unknown directional fusion mode: {fusion_mode!r}")

        if not anchor_modality.isidentifier():
            raise ValueError("Invalid anchor modality identifier")

        if (
            not prototype_modalities
            or len(set(prototype_modalities)) != len(prototype_modalities)
            or any(not modality.isidentifier() for modality in prototype_modalities)
        ):
            raise ValueError(
                "Configure a nonempty list of distinct prototype modalities"
            )

        self.anchor_modality = anchor_modality
        self.prototype_modalities = tuple(prototype_modalities)
        missing = set(missing_modalities or ())
        if not missing <= {anchor_modality, *prototype_modalities}:
            raise ValueError(f"Unknown missing modalities: {sorted(missing)}")

        if ensemble_aggregation not in (None, "mean_residual", "mean_probability"):
            raise ValueError(f"Unknown ensemble aggregation: {ensemble_aggregation!r}")

        if ensemble_aggregation is not None and (
            fusion_mode != "bidirectional" or missing
        ):
            raise ValueError(
                "Corpus ensemble requires bidirectional fusion with all modalities"
            )

        self.ensemble_aggregation = ensemble_aggregation
        self.missing_anchor = anchor_modality in missing
        self.missing_prototypes = tuple(
            modality in missing for modality in self.prototype_modalities
        )
        self.fusion_mode = fusion_mode
        self.cross_targets = cross_targets[fusion_mode]
        width = len(prototype_modalities)
        self.bias = nn.Parameter(torch.zeros(len(CORPORA), len(TARGETS)))
        self.w_own = nn.Parameter(torch.zeros(len(CORPORA), len(TARGETS), width))
        self.w_cross: nn.Parameter | None = None
        self.alpha: nn.Parameter | None = None
        if self.cross_targets:
            self.w_cross = nn.Parameter(
                torch.zeros(len(CORPORA), len(self.cross_targets), width)
            )

        if fusion_mode == "confidence_gated":
            self.alpha = nn.Parameter(torch.zeros_like(self.bias))

    def forward(self, batch: Batch) -> ModelOutput:
        """Add own and directional cross-task residuals to the audio anchor."""
        anchor_key = f"{self.anchor_modality}_logits"
        anchor = batch.inputs.get(anchor_key)
        if (
            anchor is None
            or anchor.ndim != 2
            or anchor.shape[1] != len(TARGETS)
            or not anchor.is_floating_point()
        ):
            raise ValueError(
                f"Expected floating-point {anchor_key} [batch, {len(TARGETS)}]"
            )

        base_logits = anchor.float()
        if self.ensemble_aggregation is not None:
            if self.training:
                raise ValueError("Corpus ensemble requires evaluation mode")

            branch_terms = []
            for index, corpus in enumerate(CORPORA):
                branch_ids = torch.full(
                    (base_logits.shape[0],),
                    index,
                    dtype=torch.long,
                    device=base_logits.device,
                )
                terms = self.fusion_terms(
                    batch, base_logits, branch_ids, f"_{corpus.lower()}"
                )
                branch_terms.append(terms)

            deltas = torch.stack([terms["delta"] for terms in branch_terms])
            if self.ensemble_aggregation == "mean_residual":
                delta = deltas.mean(dim=0)
                logits = base_logits + delta
            else:
                branch_logits = base_logits + deltas
                log_positive = torch.logsumexp(F.logsigmoid(branch_logits), dim=0)
                log_negative = torch.logsumexp(F.logsigmoid(-branch_logits), dim=0)
                logits = log_positive - log_negative
                delta = logits - base_logits

            return ModelOutput(
                preds=logits,
                aux={
                    "base_logits": base_logits,
                    "delta": delta,
                    "cross_weight_l2": branch_terms[0]["cross_weight_l2"],
                },
            )

        corpus_ids = batch.inputs.get("corpus_id")
        if (
            corpus_ids is None
            or corpus_ids.shape != (base_logits.shape[0],)
            or corpus_ids.dtype != torch.long
        ):
            raise ValueError("Expected corpus_id [batch] as torch.long")

        if ((corpus_ids < 0) | (corpus_ids >= len(CORPORA))).any():
            raise ValueError("corpus_id must be 0 (CARE) or 1 (WSM)")

        terms = self.fusion_terms(batch, base_logits, corpus_ids)
        return ModelOutput(preds=terms["base_logits"] + terms["delta"], aux=terms)

    def fusion_terms(
        self,
        batch: Batch,
        base_logits: torch.Tensor,
        corpus_ids: torch.Tensor,
        score_suffix: str = "",
    ) -> dict[str, torch.Tensor]:
        """Compute the residual using the supplied corpus indices and score keys."""
        modality_scores = []
        for modality in self.prototype_modalities:
            key = f"{modality}_prototype_scores{score_suffix}"
            scores = batch.inputs.get(key)
            if (
                scores is None
                or scores.shape != base_logits.shape
                or not scores.is_floating_point()
            ):
                raise ValueError(
                    f"Expected floating-point {key} with shape {tuple(base_logits.shape)}"
                )

            modality_scores.append(scores.float())

        scores = torch.stack(modality_scores, dim=-1)
        if not (torch.isfinite(base_logits).all() & torch.isfinite(scores).all()):
            raise ValueError("Expected finite anchor logits and prototype scores")

        if self.missing_anchor or any(self.missing_prototypes):
            if self.training:
                raise ValueError("Missing modality masking requires evaluation mode")

            if self.missing_anchor:
                base_logits = torch.zeros_like(base_logits)

            missing = torch.tensor(
                self.missing_prototypes, dtype=torch.bool, device=scores.device
            )
            scores = scores.masked_fill(missing, 0)

        own_contributions = scores * self.w_own[corpus_ids]
        own_residual = own_contributions.sum(dim=-1)
        cross_residual = torch.zeros_like(own_residual)
        residual = own_residual
        aux = {"base_logits": base_logits, "own_residual": own_residual}
        if self.w_cross is not None:
            cross_contributions = (
                scores.flip(dims=(1,))[:, self.cross_targets] * self.w_cross[corpus_ids]
            )
            active_cross = cross_contributions.sum(dim=-1)
            if self.alpha is not None:
                confidence = (2 * base_logits.sigmoid() - 1).abs()
                gate = (self.alpha[corpus_ids] * confidence).sigmoid()
                active_cross = gate * active_cross
                aux.update(confidence=confidence, gate=gate)

            if len(self.cross_targets) == len(TARGETS):
                cross_residual = active_cross
            else:
                inactive = cross_residual[:, :1]
                parts = (
                    (active_cross, inactive)
                    if self.cross_targets == (0,)
                    else (inactive, active_cross)
                )
                cross_residual = torch.cat(parts, dim=1)

            if self.fusion_mode == "bidirectional":
                # Keep the six-term reduction order of the previous cross-task model.
                residual = torch.cat(
                    (own_contributions, cross_contributions), dim=-1
                ).sum(dim=-1)
            else:
                residual = own_residual + cross_residual

            aux["cross_weight_l2"] = self.w_cross.float().square().sum()

        delta = self.bias[corpus_ids] + residual
        aux.update(delta=delta, cross_residual=cross_residual)
        return aux


@MODELS.register("carewsm_directional_cross_task_prototype_residual_fusion_model")
def carewsm_directional_cross_task_prototype_residual_fusion_model(
    context: Any | None = None, **params: Any
) -> CAREWSMDirectionalCrossTaskPrototypeResidualFusionModel:
    """Build the configured directional residual model."""
    return CAREWSMDirectionalCrossTaskPrototypeResidualFusionModel(**params)
