"""Export checkpoint features and logits using Chimera evaluation."""

import argparse
from pathlib import Path

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel
from chimera_ml.training.builders import (
    BuildContext,
    build_callbacks,
    build_datamodule,
    build_loss,
    build_model,
    build_optimizer,
    build_train_config,
)
from chimera_ml.training.trainer import Trainer


def pack_audio_features(
    model: BaseModel, batch: Batch, output: ModelOutput
) -> torch.Tensor:
    """Pack shared, Depression, and Parkinson embeddings for Chimera's cache."""
    return torch.cat(
        [output.aux[key] for key in ("features", "depression_features", "pd_features")],
        dim=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    config = ExperimentConfig.from_yaml(str(args.config))
    context = BuildContext(config=config, stage="eval")
    data = context.register(build_datamodule(config.section("data"), context=context))
    model = context.register(build_model(config.section("model"), context=context))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"], strict=True)
    settings = build_train_config(config.section("train"))
    callbacks = build_callbacks(config.get("callbacks"), context=context)
    trainer = Trainer(
        model=model,
        loss_fn=build_loss(config.section("loss"), context=context),
        optimizer=build_optimizer(config.section("optimizer"), model, context=context),
        metrics=[],
        config=settings,
        callbacks=callbacks,
    )
    loaders = {"train": data.train_dataloader(), **data.val_dataloader()}
    if args.include_test:
        loaders.update(data.test_dataloader())

    trainer.evaluate(loaders, with_features=True, feature_extractor=pack_audio_features)
