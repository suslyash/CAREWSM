import torch

from fusion.models.vt012_models import VT012FeatureAnchoredM2


class Batch:
    def __init__(self, audio: torch.Tensor) -> None:
        self.inputs = {
            "video": torch.randn(3, 1, 128),
            "text": torch.randn(3, 1, 64),
            "video_logits": torch.randn(3, 1, 2),
            "text_logits": torch.randn(3, 1, 2),
            "audio_logits": audio,
        }


def test_vt012_audio_anchor_initialization_and_shift() -> None:
    model = VT012FeatureAnchoredM2(anchor="audio")
    batch = Batch(torch.randn(3, 1, 2))
    output = model(batch)
    assert sum(parameter.numel() for parameter in model.parameters()) == 29_956
    assert torch.equal(output.preds, batch.inputs["audio_logits"][:, 0])
    shifted = Batch(batch.inputs["audio_logits"].clone())
    shifted.inputs["audio_logits"] += 0.5
    shifted_output = model(shifted)
    assert torch.allclose(
        shifted_output.preds - output.preds, torch.full((3, 2), 0.5)
    )
    assert torch.equal(shifted_output.aux["delta"], output.aux["delta"])


def test_vt012_video_and_text_are_the_only_feature_tokens() -> None:
    model = VT012FeatureAnchoredM2(anchor="audio")
    batch = Batch(torch.randn(3, 1, 2))
    del batch.inputs["video_logits"]
    del batch.inputs["text_logits"]
    output = model(batch)
    assert output.preds.shape == (3, 2)


def test_vt012_audio_anchor_does_not_require_audio_features() -> None:
    model = VT012FeatureAnchoredM2(anchor="audio")
    batch = Batch(torch.randn(3, 1, 2))
    del batch.inputs["video_logits"]
    del batch.inputs["text_logits"]
    output = model(batch)
    assert output.aux["delta"].shape == (3, 2)


def test_vt012_all_anchor_variants_have_identical_capacity() -> None:
    counts = {
        anchor: sum(
            parameter.numel()
            for parameter in VT012FeatureAnchoredM2(anchor=anchor).parameters()
        )
        for anchor in ("video", "text", "audio")
    }
    assert counts == {"video": 29_956, "text": 29_956, "audio": 29_956}
