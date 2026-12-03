"""Scientific mechanism, matched comparisons, and registry checks for AV-010."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

import chimera_plugin
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from audio.loss.carewsm_masked_bce_loss import CAREWSMMaskedBCELoss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/fusion"))
from advanced_study import MODELS as STUDY_MODELS, matrix
from audit_advanced import inspect
from report_advanced import add_means, aggregate, paired

SETS = [
    ("audio", "video"),
    ("audio", "text"),
    ("video", "text"),
    ("audio", "video", "text"),
]
DIMENSIONS = {"audio": 64, "video": 128, "text": 64}


def batch(modalities):
    return Batch(
        inputs={m: torch.randn(4, 1, DIMENSIONS[m]) for m in modalities},
        targets=torch.tensor([[0.0, float("nan")], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        masks={
            "observed_targets": torch.tensor(
                [[True, False], [True, True], [True, True], [True, True]]
            )
        },
    )


CASES = [
    (a, s)
    for a in ("text_guided", "token_attention", "shared_private", "concat")
    for s in SETS
    if a != "text_guided" or "text" in s
]
CASES += [("unimodal", (m,)) for m in DIMENSIONS]


@pytest.mark.parametrize("architecture,modalities", CASES)
def test_mechanisms_receive_gradients_and_each_input_matters(architecture, modalities):
    chimera_plugin.register()
    torch.manual_seed(5)
    model = MODELS.create(
        STUDY_MODELS[architecture],
        modalities=modalities,
        dimensions=DIMENSIONS,
        hidden_dim=64,
        dropout=0.0,
    )
    model.eval()
    inputs = batch(modalities)
    output = model(inputs)
    assert output.preds.shape == (4, 2)
    loss = CAREWSMMaskedBCELoss()(output, inputs)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
    for modality in modalities:
        changed = copy.deepcopy(inputs)
        changed.inputs[modality] = torch.randn_like(changed.inputs[modality])
        alternative = model(changed)
        assert not torch.allclose(output.preds, alternative.preds)
        if architecture == "token_attention":
            index = next(i for i, m in enumerate(modalities) if m != modality)
            assert not torch.allclose(
                output.aux["attention_weights"], alternative.aux["attention_weights"]
            )
            assert not torch.allclose(
                output.aux["contextualized"][:, index],
                alternative.aux["contextualized"][:, index],
            )
        if architecture == "text_guided" and modality == "text":
            assert all(
                not torch.allclose(value, alternative.aux["channel_gates"][m])
                for m, value in output.aux["channel_gates"].items()
            )
    changed = copy.deepcopy(inputs)
    changed.targets[:] = 1
    assert torch.equal(model(changed).preds, output.preds)


def test_exact_matrix_and_common_validity_policy():
    import yaml

    rows = matrix()
    assert len(rows) == 355
    counts = {a: sum(r["architecture"] == a for r in rows) for a in STUDY_MODELS}
    assert counts == dict(
        text_guided=70, token_attention=85, shared_private=85, concat=85, unimodal=30
    )
    for row in rows:
        cfg = yaml.safe_load(Path(row["config"]).read_text())
        assert cfg["data"]["params"]["common_cohort"] is True
        assert cfg["data"]["params"]["validity_manifest"].endswith(
            "audit/availability.csv"
        )
        assert (
            cfg["callbacks"][1]["params"]["monitor"]
            == "val_mean_corpora_tasks/macro_recall"
        )


def test_validity_distinguishes_corrupt_empty_shape_and_nonfinite(tmp_path):
    import pickle

    path = tmp_path / "features.pickle"
    assert inspect(path, 64)[0] == "missing"
    path.touch()
    assert inspect(path, 64)[0] == "zero_byte"
    path.write_bytes(b"invalid")
    assert inspect(path, 64)[0] == "unreadable"
    for payload, expected in [
        ({}, "schema_mismatch"),
        ({"shared_features": np.empty((0, 64))}, "empty"),
        ({"shared_features": np.zeros((2, 64))}, "invalid_shape_dtype"),
        ({"shared_features": np.full((1, 64), np.nan)}, "nan_inf"),
        ({"shared_features": np.zeros((1, 64), dtype=np.float32)}, "valid"),
    ]:
        path.write_bytes(pickle.dumps(payload))
        assert inspect(path, 64)[0] == expected


def test_audio_selection_ignores_test_and_requires_all_folds():
    rows = []
    from collect_results import COMPONENTS, METRICS

    for name, val, test in [
        ("unimodal__A1", 0.8, 0.7),
        ("unimodal__A2", 0.7, 0.99),
        ("concat__A1_T9", 0.82, 0.69),
    ]:
        for fold in range(5):
            values = {
                f"{split}_{component}_{metric}": score + fold * 0.001
                for split, score in [("val", val), ("test", test)]
                for component in COMPONENTS
                for metric in METRICS
            }
            rows.append(
                dict(
                    configuration=name,
                    architecture=name.split("__")[0],
                    modalities="audio" if name.startswith("unimodal") else "audio+text",
                    features=name.split("__")[1],
                    fold=fold,
                    **add_means(values),
                )
            )
    summaries = aggregate(rows)
    comparisons, control = paired(rows, summaries)
    assert control["configuration"] == "unimodal__A1"
    assert comparisons[0]["val_substantive_improvement"]
    assert not comparisons[0]["both_val_and_descriptive_test_improved"]
    assert comparisons[0][
        "test_average_average_macro_recall_delta_mean"
    ] == pytest.approx(-0.01)
    assert len(aggregate(rows[:-1])) == 2


def test_selected_checkpoint_evaluation_and_val_only_ablations(tmp_path, monkeypatch):
    """Exercise installed Trainer evaluation with a synthetic checkpoint, no fit."""
    from types import SimpleNamespace
    import yaml
    import chimera_ml.training.builders as builders
    from report_advanced import evaluate_selected

    chimera_plugin.register()
    modalities = ("audio", "text")
    cfg = yaml.safe_load(
        Path("configs/fusion/advanced/concat__A1_T9__fold0.yaml").read_text()
    )
    cfg["train"]["params"].update(device="cpu", mixed_precision=False)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    model = MODELS.create(cfg["model"]["name"], **cfg["model"]["params"])
    directory = tmp_path / "runtime"
    (directory / "checkpoints").mkdir(parents=True)
    checkpoint_path = (
        directory / "checkpoints/epoch=1_val_mean_corpora_tasks_macro_recall=0.5000.pt"
    )
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1}, checkpoint_path)
    populations = {
        name: [batch(modalities)]
        for name in ("val_care", "val_wsm", "test_care", "test_wsm")
    }
    module = SimpleNamespace(
        val_dataloader=lambda: populations,
        views={name: range(4) for name in populations},
    )
    monkeypatch.setattr(builders, "build_datamodule", lambda *args, **kwargs: module)
    result = evaluate_selected(path, directory)
    assert len(result["metrics"]) == 48
    assert len(result["val_zero_input_ablations"]) == 4
    assert all(key.startswith("val_") for key in result["val_zero_input_ablations"])
    assert result["selected_epoch"] == 1


def test_runner_resumes_evaluation_without_retraining_and_skips_completed(
    tmp_path, monkeypatch
):
    """Use fake subprocess artifacts to test interruption/retry without GPU jobs."""
    import json
    import advanced_study as study
    import report_advanced
    from types import SimpleNamespace
    from collect_results import sha256
    from mlflow import tracking

    root = tmp_path
    runtime_root = root / "logs"
    audit_root = runtime_root / "audit"
    audit_root.mkdir(parents=True)
    validity = audit_root / "availability.csv"
    validity.write_text("synthetic")
    (audit_root / "audit.json").write_text(
        json.dumps({"availability_sha256": sha256(validity), "split_sha256": {}})
    )
    config = root / "config.yaml"
    config.write_text("data:\n  params: {}\n")
    row = dict(
        run_name="concat__A1_T9__fold0",
        config="config.yaml",
        config_sha256=sha256(config),
        fold="0",
        features="audio_id1+text_id9",
        architecture="concat",
    )
    monkeypatch.setattr(study, "ROOT", root)
    monkeypatch.setattr(study, "RUNTIME", runtime_root)
    monkeypatch.setattr(study, "VALIDITY", validity)
    monkeypatch.setattr(study, "matrix", lambda: [row])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        study.subprocess,
        "check_output",
        lambda args, **kw: "source-sha" if "rev-parse" in args else "",
    )
    directory = runtime_root / (row["run_name"] + "_date_model_hash")
    attempts = []

    def fake_train(*args, **kwargs):
        attempts.append(1)
        (directory / "checkpoints").mkdir(parents=True)
        (
            directory
            / "checkpoints/epoch=1_val_mean_corpora_tasks_macro_recall=0.6000.pt"
        ).write_bytes(b"synthetic")
        (directory / "train.log").write_text("Training complete")
        (directory / "summary.txt").write_text(
            "epoch;val_mean_corpora_tasks_macro_recall\n1;0.6000\n2;0.5000\n"
        )

    monkeypatch.setattr(study.subprocess, "run", fake_train)
    monkeypatch.setattr(study, "mlflow_ids", lambda path: {directory.name: "run-id"})
    monkeypatch.setattr(
        tracking,
        "MlflowClient",
        lambda **kw: SimpleNamespace(
            get_run=lambda run: SimpleNamespace(
                info=SimpleNamespace(artifact_uri="local-artifacts")
            )
        ),
    )
    evaluations = []

    def fake_evaluate(*args):
        evaluations.append(1)
        if len(evaluations) == 1:
            raise RuntimeError("evaluation interrupted")
        selected = next((directory / "checkpoints").glob("*.pt"))
        return dict(checkpoint_sha256=sha256(selected))

    monkeypatch.setattr(report_advanced, "evaluate_selected", fake_evaluate)
    with pytest.raises(RuntimeError, match="evaluation interrupted"):
        study.run()
    study.run()
    study.run()
    assert len(attempts) == 1
    assert len(evaluations) == 2
    assert "COMPLETED" in (runtime_root / "run_ledger.csv").read_text()
    # A smoke/empty subprocess and a TEST-selected epoch cannot count as complete.
    (directory / "summary.txt").write_text(
        "epoch;val_mean_corpora_tasks_macro_recall\n1;0.6000\n2;0.7000\n"
    )
    assert not study.trained(directory)
    assert not study.trained(tmp_path / "empty")
