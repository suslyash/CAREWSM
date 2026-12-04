"""Focused AV-013 architecture and masking invariants."""

import torch
from chimera_ml.core.batch import Batch

import chimera_plugin
from fusion.models.av013_models import (
    HierarchicalTextResidual,
    TrimodalFeatureAnchoredM2,
)


def batch() -> Batch:
    return Batch(
        inputs={
            "audio": torch.randn(4, 1, 64),
            "video": torch.randn(4, 1, 128),
            "text": torch.randn(4, 1, 64),
            "audio_logits": torch.randn(4, 1, 2),
            "video_logits": torch.randn(4, 1, 2),
            "text_logits": torch.randn(4, 1, 2),
        },
        targets=torch.tensor([[0.0, float("nan")], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        masks={
            "observed_targets": torch.tensor([[1, 0], [1, 1], [1, 1], [1, 1]]).bool()
        },
    )


def test_hierarchical_and_trimodal_initial_anchor_and_text_disable():
    chimera_plugin.register()
    torch.manual_seed(5)
    values = batch()
    for model in (
        HierarchicalTextResidual(),
        TrimodalFeatureAnchoredM2(),
        HierarchicalTextResidual(reliability=True),
    ):
        output = model(values)
        assert torch.equal(output.preds, values.inputs["audio_logits"][:, 0])
        assert output.preds.shape == (4, 2)
        assert torch.isfinite(output.preds).all()
    hierarchical = HierarchicalTextResidual()
    output = hierarchical(values)
    assert torch.equal(output.preds, output.aux["av_logits"])
    values.inputs["text"] = torch.randn_like(values.inputs["text"])
    assert torch.equal(
        hierarchical(values, disable_text=True).preds, output.aux["av_logits"]
    )


def test_relevant_parameters_receive_gradients_after_one_update():
    torch.manual_seed(5)
    values = batch()
    model = HierarchicalTextResidual(reliability=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model(values).preds.sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    model(values).preds.sum().backward()
    for name in (
        "av.attention.in_proj_weight",
        "text_projection.1.weight",
        "text_delta_heads.0.weight",
        "text_gate_heads.0.weight",
    ):
        parameter = dict(model.named_parameters())[name]
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
