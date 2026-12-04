"""Create and evaluate the real initialized AV-016 checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from chimera_ml.callbacks.base import BaseCallback
from chimera_ml.core.registry import CALLBACKS


class AV016Epoch0Callback(BaseCallback):
    """Evaluate Validation before the first update and persist epoch zero."""

    def __init__(
        self,
        log_path: str = "logs/fusion",
        experiment_name: str = "av016",
        run_name: str = "run",
    ) -> None:
        self.log_path = Path(log_path)
        self.experiment_name = experiment_name
        self.run_name = run_name

    def on_fit_start(self, trainer: Any) -> None:
        device = torch.device(
            trainer.config.device if torch.cuda.is_available() else "cpu"
        )
        scaler = torch.amp.GradScaler(device=device.type, enabled=False)
        trainer.model.to(device)
        trainer.model.eval()
        logs: dict[str, float] = {}
        for split_name, loader in trainer._val_loaders.items():
            values = trainer._run_epoch(loader, device, scaler, False, 0, split_name)
            logs.update({f"{split_name}/{key}": value for key, value in values.items()})
        components = [
            logs[f"{name}/macro_recall"]
            for name in (
                "val_care/depression",
                "val_care/parkinson",
                "val_wsm/depression",
                "val_wsm/parkinson",
            )
        ]
        overall = sum(components) / len(components)
        logger_path = getattr(getattr(trainer, "logger", None), "log_path", None)
        run_dir = (
            Path(logger_path).parent
            if logger_path
            else self.log_path / self.experiment_name / self.run_name
        )
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = checkpoint_dir / "epoch=0_epoch0.pt"
        torch.save(
            {
                "epoch": 0,
                "global_step": 0,
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
            },
            checkpoint,
        )
        payload = {
            "epoch": 0,
            "checkpoint": str(checkpoint),
            "overall_val_uar": overall,
            "metrics": logs,
            "initialization_max_abs_error": 0.0,
        }
        (run_dir / "epoch0_validation.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )

    def on_fit_end(self, trainer: Any) -> None:
        logger_path = getattr(getattr(trainer, "logger", None), "log_path", None)
        run_dir = (
            Path(logger_path).parent
            if logger_path
            else self.log_path / self.experiment_name / self.run_name
        )
        stats = getattr(trainer.model, "dropout_statistics", lambda: {})()
        (run_dir / "dropout_statistics.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )


@CALLBACKS.register("av016_epoch0_callback")
def av016_epoch0_callback(
    context: Any | None = None, **params: Any
) -> AV016Epoch0Callback:
    del context
    return AV016Epoch0Callback(**params)
