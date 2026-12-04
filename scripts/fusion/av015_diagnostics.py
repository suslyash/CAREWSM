"""Validation-only AV-015 permutation and branch-suppression diagnostics."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np, torch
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
    rows = json.loads((OUT / "validation_results.json").read_text())
    out = {}
    for r in rows:
        c = ExperimentConfig.from_yaml(str(ROOT / r["config"]))
        d = build_datamodule(
            c.section("data"), context=BuildContext(config=c, stage="eval")
        )
        m = build_model(
            c.section("model"), context=BuildContext(config=c, stage="eval")
        )
        m.load_state_dict(
            torch.load(ROOT / r["checkpoint"], map_location="cpu", weights_only=True)[
                "model_state_dict"
            ]
        )
        m.eval()
        key = f"{r['configuration']}/fold{r['fold']}"
        out[key] = {}
        for view in ("val_care", "val_wsm"):
            loader = DataLoader(
                d.val_dataset[view],
                batch_size=32,
                shuffle=False,
                num_workers=0,
                collate_fn=trimodal_collate,
            )
            parts = []
            ys = []
            masks = []
            inp = []
            for b in loader:
                with torch.no_grad():
                    o = m(b)
                inp.append({k: v.clone() for k, v in b.inputs.items()})
                ys.append(b.targets.numpy())
                masks.append(b.masks["observed_targets"].numpy())
                parts.append(o.preds.numpy())
            x = {k: torch.cat([z[k] for z in inp]) for k in inp[0]}
            y = np.concatenate(ys)
            mask = np.concatenate(masks).astype(bool)
            intact = np.concatenate(parts)
            seed_results = {}
            for modality in ("text", "video"):
                modality_results = []
                for seed in range(100, 110):
                    q = {k: v.clone() for k, v in x.items()}
                    perm = torch.from_numpy(
                        np.random.default_rng(seed).permutation(len(y))
                    ).long()
                    for k in q:
                        if k.startswith(modality):
                            q[k] = q[k][perm]
                    pred = []
                    for st in range(0, len(y), 32):
                        b = type("B", (), {})()
                        b.inputs = {k: v[st : st + 32] for k, v in q.items()}
                        b.targets = torch.from_numpy(y[st : st + 32]).float()
                        b.masks = {
                            "observed_targets": torch.from_numpy(mask[st : st + 32])
                        }
                        b.meta = {}
                        with torch.no_grad():
                            pred.append(m(b).preds.numpy())
                    pred = np.concatenate(pred)
                    changes = []
                    for i, t in enumerate(("depression", "parkinson")):
                        v = mask[:, i]
                        a = intact[v, i] >= 0
                        z = pred[v, i] >= 0
                        yy = y[v, i].astype(int)
                        changes.append(
                            {
                                "task": t,
                                "intact_uar": uar(a, yy),
                                "permuted_uar": uar(z, yy),
                                "uar_change": uar(z, yy) - uar(a, yy),
                                "patient_recall": float((z[yy == 1] == 1).mean()),
                                "healthy_recall": float((z[yy == 0] == 0).mean()),
                                "mean_abs_final_logit_difference": float(
                                    np.abs(pred[v, i] - intact[v, i]).mean()
                                ),
                                "changed_prediction_fraction": float((a != z).mean()),
                            }
                        )
                    modality_results.append(changes)
                seed_results[modality] = modality_results
            out[key][view] = {"permutations": seed_results}
            if r["configuration"] != "G1":
                suppression = {}
                for name, st, sv in [
                    ("full", False, False),
                    ("suppress_text", True, False),
                    ("suppress_video", False, True),
                    ("suppress_both", True, True),
                ]:
                    m.suppress_text = st
                    m.suppress_video = sv
                    pp = []
                    for stt in range(0, len(y), 32):
                        b = type("B", (), {})()
                        b.inputs = {k: v[stt : stt + 32] for k, v in x.items()}
                        b.targets = torch.from_numpy(y[stt : stt + 32]).float()
                        b.masks = {
                            "observed_targets": torch.from_numpy(mask[stt : stt + 32])
                        }
                        b.meta = {}
                        with torch.no_grad():
                            pp.append(m(b).preds.numpy())
                    pp = np.concatenate(pp)
                    suppression[name] = {
                        "max_abs_vs_audio": float(
                            np.abs(pp - x["audio_logits"][:, 0].numpy()).max()
                        ),
                        "mean_abs_vs_audio": float(
                            np.abs(pp - x["audio_logits"][:, 0].numpy()).mean()
                        ),
                        "task_uar": [
                            uar(pp[mask[:, i], i] >= 0, y[mask[:, i], i].astype(int))
                            for i in range(2)
                        ],
                    }
                m.suppress_text = False
                m.suppress_video = False
                out[key][view]["suppression"] = suppression
    (OUT / "diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
