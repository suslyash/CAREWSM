"""Write model-only GRAF weights in the canonical source-keyed format."""

import argparse
from pathlib import Path

import torch
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import build_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = ExperimentConfig.from_yaml(str(args.config))
    section = config.section("model")
    model = build_model(section)
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = original["model_state_dict"]
    sources = {}
    for source in section["params"]["feature_dimensions"]:
        family = source.split("_", 1)[0]
        if family in sources:
            raise ValueError(
                f"Historical weights have no unique projection for {family!r}"
            )

        sources[family] = source

    migrated = {}
    for name, value in state.items():
        if name == "queries":
            for task, query in enumerate(value):
                migrated[f"queries.{task}"] = query.clone()

        elif name.startswith("projections."):
            _, family, suffix = name.split(".", 2)
            migrated[f"projections.{sources[family]}.{suffix}"] = value
        else:
            migrated[name] = value

    model.load_state_dict(migrated, strict=True)
    with args.output.open("xb") as handle:
        torch.save({"model_state_dict": migrated}, handle)
