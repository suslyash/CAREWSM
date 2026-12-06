import torch

from audio.loss.carewsm_batch01_losses import (
    CAREWSMWeightedDepressionParkinsonBCELoss,
)
from fusion.loss.mtl001_loss import CAREWSMMTL001Loss, _cagrad_two_stable
from fusion.models.av013_models import TrimodalFeatureAnchoredM2
from fusion.models.feature_anchored_m2 import FeatureAnchoredM2
from fusion.models.vt012_models import VT012FeatureAnchoredM2


class Batch:
    def __init__(self) -> None:
        self.inputs = {
            "audio": torch.randn(4, 1, 64),
            "video": torch.randn(4, 1, 128),
            "text": torch.randn(4, 1, 64),
            "audio_logits": torch.randn(4, 1, 2),
        }
        self.targets = torch.randint(0, 2, (4, 2)).float()
        self.masks = {"observed_targets": torch.ones(4, 2, dtype=torch.bool)}
        self.meta = None

    def get_masks(self, name: str):
        return self.masks.get(name)


def test_equal_loss_and_gradient_match_multimodal_l1() -> None:
    torch.manual_seed(5)
    batch = Batch()
    model = FeatureAnchoredM2()
    output = model(batch)
    expected = CAREWSMWeightedDepressionParkinsonBCELoss(1.759119861030689, 2.358878504672897)
    actual = CAREWSMMTL001Loss(
        method="equal",
        depression_pos_weight=1.759119861030689,
        parkinson_pos_weight=2.358878504672897,
    )
    actual.bind_model(model)
    expected_loss = expected(output, batch)
    actual_loss = actual(output, batch)
    assert torch.allclose(actual_loss, expected_loss)
    expected_loss.backward(retain_graph=True)
    expected_gradients = [parameter.grad.detach().clone() for parameter in model.parameters()]
    model.zero_grad(set_to_none=True)
    actual_loss.backward()
    for parameter, expected_gradient in zip(model.parameters(), expected_gradients, strict=True):
        assert torch.allclose(parameter.grad, expected_gradient)


def test_mtl001_ownership_and_capacity() -> None:
    models = [FeatureAnchoredM2(), TrimodalFeatureAnchoredM2(), VT012FeatureAnchoredM2("audio")]
    expected = [29_956, 34_244, 29_956]
    for model, capacity in zip(models, expected, strict=True):
        loss = CAREWSMMTL001Loss(
            method="equal",
            depression_pos_weight=1.75,
            parkinson_pos_weight=2.35,
        )
        loss.bind_model(model)
        ownership = loss.ownership_elements
        assert ownership["total"] == capacity
        assert ownership["total"] == ownership["shared"] + ownership["depression"] + ownership["parkinson"]


def test_all_mtl_methods_produce_finite_loss_and_gradients() -> None:
    for method in ("equal", "stch", "progress", "ra_stch", "gradnorm", "pcgrad", "cagrad", "dbmtl"):
        model = TrimodalFeatureAnchoredM2()
        batch = Batch()
        loss = CAREWSMMTL001Loss(
            method=method,
            depression_pos_weight=1.75,
            parkinson_pos_weight=2.35,
        )
        loss.bind_model(model)
        value = loss(model(batch), batch)
        assert torch.isfinite(value)
        value.backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_cagrad_degenerate_simplex_is_finite() -> None:
    combined, weights = _cagrad_two_stable(
        torch.zeros(16), torch.zeros(16), calpha=0.5
    )
    assert torch.isfinite(combined).all()
    assert torch.isfinite(torch.as_tensor(weights)).all()
    assert abs(float(weights.sum()) - 1.0) < 1.0e-10
