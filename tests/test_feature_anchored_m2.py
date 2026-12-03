"""Scientific invariants of feature attention with stored audio logits."""

from unittest.mock import patch

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import BuildContext, build_loss, build_model

import chimera_plugin
from fusion.models.av012_models import AV012Fusion


def test_original_attention_initialization_and_stored_anchor_gradients():
    chimera_plugin.register()
    config = ExperimentConfig.from_yaml(
        "configs/fusion/av012_feature_anchor/av__m2__l1__fold0.yaml"
    )
    context = BuildContext(config=config, stage="train")
    torch.manual_seed(5)
    with patch("torch.load", side_effect=AssertionError("checkpoint load forbidden")):
        model = build_model(config.section("model"), context=context)
    # Build only the historical trainable block, without constructing its anchor.
    old_block = AV012Fusion.__new__(AV012Fusion)
    torch.nn.Module.__init__(old_block)
    old_block.architecture = "m2"
    old_block.modalities = ("audio", "video")
    old_block.dimensions = {"audio": 64, "video": 128}
    torch.manual_seed(5)
    old_block._build_block()
    assert model.state_dict().keys() == old_block.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(value, old_block.state_dict()[name]), name

    batch = Batch(
        inputs={
            "audio": torch.randn(4, 1, 64),
            "video": torch.randn(4, 1, 128),
            "audio_logits": torch.tensor([[[2.0, -3.0]], [[-1.0, 4.0]]] * 2),
        },
        targets=torch.tensor([[0.0, float("nan")], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        masks={
            "observed_targets": torch.tensor([[1, 0], [1, 1], [1, 1], [1, 1]]).bool()
        },
    )
    loss_fn = build_loss(config.section("loss"), context=context)
    assert torch.equal(model(batch).preds, batch.inputs["audio_logits"][:, 0])
    assert not hasattr(model, "base")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
    loss_fn(model(batch), batch).backward()
    optimizer.step()
    optimizer.zero_grad()
    output = model(batch)
    loss_fn(output, batch).backward()
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad and parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    # The residual must depend on both high-dimensional feature inputs.
    for modality in ("audio", "video"):
        original = batch.inputs[modality]
        batch.inputs[modality] = torch.randn_like(original)
        assert not torch.equal(model(batch).aux["delta"], output.aux["delta"])
        batch.inputs[modality] = original
