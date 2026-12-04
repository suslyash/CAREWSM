import torch
from chimera_ml.core.batch import Batch

from fusion.models.av014_models import DiseaseSpecificAudioAnchoredFusion


def batch() -> Batch:
    inputs = {}
    for modality, dimension in (("audio", 64), ("video", 128), ("text", 64)):
        inputs[modality] = torch.randn(3, 1, dimension)
        inputs[f"{modality}_depression_features"] = torch.randn(3, 1, dimension)
        inputs[f"{modality}_pd_features"] = torch.randn(3, 1, dimension)
        inputs[f"{modality}_logits"] = torch.randn(3, 1, 2)
    return Batch(inputs=inputs, targets=torch.zeros(3, 2), masks={}, meta={})


def test_audio_anchor_initializes_to_stored_logits():
    data = batch()
    model = DiseaseSpecificAudioAnchoredFusion(
        modalities=("audio", "video", "text"),
        dimensions={"audio": 64, "video": 128, "text": 64},
    )
    output = model(data)
    assert output.preds.shape == (3, 2)
    assert torch.equal(output.preds, data.inputs["audio_logits"][:, 0])
    assert torch.allclose(output.aux["gate"], torch.full((3, 2), 0.5))


def test_disease_specific_only_does_not_read_shared_inputs():
    full = batch()
    reduced = Batch(
        inputs={
            key: value
            for key, value in full.inputs.items()
            if key not in {"audio", "video", "text"}
        },
        targets=full.targets,
        masks={},
        meta={},
    )
    model = DiseaseSpecificAudioAnchoredFusion(
        modalities=("audio", "video", "text"),
        dimensions={"audio": 64, "video": 128, "text": 64},
        use_shared_features=False,
    )
    assert torch.equal(model(reduced).preds, reduced.inputs["audio_logits"][:, 0])


def test_nonzero_residual_receives_modality_gradients():
    data = batch()
    model = DiseaseSpecificAudioAnchoredFusion(
        modalities=("audio", "video", "text"),
        dimensions={"audio": 64, "video": 128, "text": 64},
    )
    with torch.no_grad():
        model.delta_heads["depression"].weight.fill_(0.1)
    model(data).preds.sum().backward()
    assert model.task_projections["video_depression"][1].weight.grad is not None
    assert model.attention["depression"].in_proj_weight.grad is not None
