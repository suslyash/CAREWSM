"""Validation-only Epoch-0 Audio-anchor and feasibility evidence for AV-015."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import chimera_plugin
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import BuildContext, build_datamodule, build_model
from fusion.data.carewsm_trimodal_dataset import trimodal_collate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/av015"


def uar(p, y):
    return float(np.mean([(p[y == i] == i).mean() for i in (0, 1) if np.any(y == i)]))


def main():
    chimera_plugin.register()
    results = []
    for g in range(1, 5):
        for fold in range(5):
            c = ExperimentConfig.from_yaml(
                str(ROOT / f"configs/fusion/av015/g{g}__fold{fold}.yaml")
            )
            ctx = BuildContext(config=c, stage="eval")
            d = build_datamodule(c.section("data"), context=ctx)
            m = build_model(c.section("model"), context=ctx)
            m.eval()
            views = {}
            for view in ("val_care", "val_wsm"):
                loader = DataLoader(
                    d.val_dataset[view],
                    batch_size=32,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=trimodal_collate,
                )
                base = []
                pred = []
                target = []
                mask = []
                for b in loader:
                    with torch.no_grad():
                        o = m(b)
                    base.append(b.inputs["audio_logits"][:, 0].numpy())
                    pred.append(o.preds.numpy())
                    target.append(b.targets.numpy())
                    mask.append(b.masks["observed_targets"].numpy())
                base = np.concatenate(base)
                pred = np.concatenate(pred)
                target = np.concatenate(target)
                mask = np.concatenate(mask)
                tasks = {}
                for i, t in enumerate(("depression", "parkinson")):
                    v = mask[:, i]
                    y = target[v, i].astype(int)
                    a = base[v, i] >= 0
                    q = pred[v, i] >= 0
                    tasks[t] = {
                        "audio_uar": uar(a, y),
                        "epoch0_uar": uar(q, y),
                        "initialization_max_abs_error": float(
                            np.abs(pred[v, i] - base[v, i]).max()
                        ),
                    }
                views[view] = tasks
            results.append({"configuration": f"G{g}", "fold": fold, "views": views})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "epoch0_validation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
