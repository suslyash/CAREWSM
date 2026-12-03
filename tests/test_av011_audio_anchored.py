"""AV-011 configuration and validation/TEST separation checks."""

import ast
from pathlib import Path

import yaml


def test_av011_matrix_has_eight_variants_and_strict_loaders():
    manifest = Path("configs/fusion/av011/manifest.csv").read_text().splitlines()
    assert len(manifest) == 41
    rows = list(yaml.safe_load(Path("configs/fusion/av011/av__e2__fold0.yaml").read_text()).items())
    config = dict(rows)
    params = config["data"]["params"]
    assert params["strict_test_split"] is True
    assert params["modalities"] == ["audio", "video"]
    assert config["model"]["params"]["mode"] == "e2"


def test_run_and_validate_are_validation_only():
    tree = ast.parse(Path("scripts/fusion/av011_study.py").read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    run_source = ast.get_source_segment(Path("scripts/fusion/av011_study.py").read_text(), functions["run"])
    validate_source = ast.get_source_segment(Path("scripts/fusion/av011_study.py").read_text(), functions["validate"])
    assert '"val"' in run_source
    assert '"test"' not in run_source
    assert '"test"' not in validate_source


def test_model_is_registered_and_uses_audio_anchor():
    source = Path("src/fusion/models/av011_models.py").read_text()
    assert '@MODELS.register("carewsm_av011_audio_anchored")' in source
    assert "base_logits + delta" in source
    assert "self.base.eval()" in source
