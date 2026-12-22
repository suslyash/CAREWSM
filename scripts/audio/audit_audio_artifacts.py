"""Audit saved audio exports for canonical TRAIN and validation samples."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import build_datamodule, build_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Compare one CARE validation recording against checkpoint forward",
    )
    args = parser.parse_args()
    config = ExperimentConfig.from_yaml(str(args.config))
    data = build_datamodule(config.section("data"))
    extraction = config.section(
        "callbacks", name="carewsm_feature_extraction_callback"
    )["params"]
    roots = {"CARE": Path(extraction["care_root"]), "WSM": Path(extraction["wsm_root"])}
    failures = 0
    compared = False
    if args.checkpoint:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(config.section("model")).to(device).eval()
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state_dict"], strict=True)
    for split in ("train", "val_care", "val_wsm"):
        records = data.populations[split]
        for index, record in enumerate(records):
            profile = record["profile_id"].removeprefix("PROFILE_")
            video = record["video_id"].removeprefix("VIDEO_")
            path = (
                roots[record["corpus"]]
                / "extracted_unimodal"
                / record["label_id"]
                / record["subgroup"]
                / f"PROFILE_{profile}"
                / f"VIDEO_{video}"
                / f"{extraction['source']}_fold{extraction['fold']}.pickle"
            )
            try:
                with path.open("rb") as handle:
                    artifact = pickle.load(handle)

                for key in (
                    "shared_features",
                    "depression_features",
                    "pd_features",
                    "logits",
                    "probs",
                ):
                    values = artifact[key]
                    shape = (2,) if key in {"logits", "probs"} else (1, 64)
                    if (
                        values.shape != shape
                        or values.dtype != np.float32
                        or not np.isfinite(values).all()
                    ):
                        raise ValueError(
                            f"{key} must contain finite float32 values of shape {shape}"
                        )
                if args.checkpoint and split == "val_care" and not compared:
                    batch = data.collate_fn([data.val_dataset[split][index]])
                    batch.inputs = {
                        name: tensor.to(device) for name, tensor in batch.inputs.items()
                    }
                    use_amp = (
                        device.type == "cuda"
                        and config.section("train")["params"]["mixed_precision"]
                    )
                    with torch.inference_mode(), torch.autocast(
                        device.type, enabled=use_amp
                    ):
                        output = model(batch)

                    for artifact_key, model_key in (
                        ("shared_features", "features"),
                        ("depression_features", "depression_features"),
                        ("pd_features", "pd_features"),
                    ):
                        np.testing.assert_allclose(
                            output.aux[model_key].float().cpu().numpy(),
                            artifact[artifact_key],
                            rtol=1e-3,
                            atol=5e-3,
                        )

                    np.testing.assert_allclose(
                        output.preds[0].float().cpu().numpy(),
                        artifact["logits"],
                        rtol=1e-3,
                        atol=5e-3,
                    )
                    compared = True

            except (
                OSError,
                EOFError,
                pickle.UnpicklingError,
                KeyError,
                ValueError,
                AttributeError,
                AssertionError,
            ) as error:
                failures += 1
                print(f"{split} {path}: {error}")

    if args.checkpoint and not compared:
        raise SystemExit("No CARE validation export passed the forward comparison")

    raise SystemExit(bool(failures))
