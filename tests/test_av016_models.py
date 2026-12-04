import torch
from chimera_ml.core.batch import Batch

from fusion.models.av016_models import AsymmetricModalityDropoutFusion


def batch(size: int = 4) -> Batch:
    return Batch(
        inputs={
            "audio": torch.randn(size, 1, 64),
            "video": torch.randn(size, 1, 128),
            "text": torch.randn(size, 1, 64),
            "audio_logits": torch.randn(size, 1, 2),
        },
        targets=torch.zeros(size, 2),
        masks={"observed_targets": torch.ones(size, 2, dtype=torch.bool)},
        meta={},
    )


def test_av016_initialization_is_exact_audio_anchor() -> None:
    inputs = batch()
    model = AsymmetricModalityDropoutFusion(audio_dropout=0.25, video_dropout=0.5)
    model.eval()
    output = model(inputs)
    assert torch.equal(output.preds, inputs.inputs["audio_logits"][:, 0])
    assert model.parameter_count == 34244


def test_av016_masked_modality_has_no_effect_after_nonzero_head() -> None:
    inputs = batch()
    model = AsymmetricModalityDropoutFusion()
    with torch.no_grad():
        model.delta_heads[0].weight.fill_(0.1)
    model.eval()
    model.set_fixed_mask(torch.tensor([[False, True, False]] * len(inputs.targets)))
    before = model(inputs).preds
    inputs.inputs["video"].add_(100.0)
    after = model(inputs).preds
    assert torch.equal(before, after)
