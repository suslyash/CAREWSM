"""Prespecified text permutation diagnostic for the frozen AV-013 winner."""

import json
import statistics
from pathlib import Path

import torch
from chimera_ml.core.config import ExperimentConfig
from chimera_ml.training.builders import BuildContext, build_datamodule, build_model

import chimera_plugin

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/av013"
COMPONENTS = ("depression", "parkinson")


def uar(
    prediction: torch.Tensor, targets: torch.Tensor, observed: torch.Tensor
) -> float:
    values = []
    for index in range(2):
        mask = observed[:, index]
        truth = targets[mask, index].long()
        predicted = prediction[mask, index]
        recalls = []
        for label in (0, 1):
            support = (truth == label).sum().item()
            recalls.append(
                float(((predicted == label) & (truth == label)).sum()) / support
            )
        values.append(sum(recalls) / 2)
    return sum(values) / 2


def collect(loader, model):
    inputs = {
        "audio": [],
        "video": [],
        "text": [],
        "audio_logits": [],
        "video_logits": [],
        "text_logits": [],
    }
    targets, observed = [], []
    with torch.no_grad():
        for batch in loader:
            for name in inputs:
                inputs[name].append(batch.inputs[name].float())
            targets.append(batch.targets)
            observed.append(batch.masks["observed_targets"])
    return (
        {name: torch.cat(values) for name, values in inputs.items()},
        torch.cat(targets),
        torch.cat(observed),
    )


def main() -> None:
    chimera_plugin.register()
    winner = json.loads((REPORT / "selected_winners.json").read_text())["winner"]
    intact, permuted = [], []
    for fold in winner["folds"]:
        config_path = (
            ROOT
            / f"configs/fusion/av013/avt__{winner['model']}__{winner['loss']}__fold{fold['fold']}.yaml"
        )
        config = ExperimentConfig.from_yaml(str(config_path))
        context = BuildContext(config=config, stage="eval")
        data = build_datamodule(config.section("data"), context=context)
        model = build_model(config.section("model"), context=context)
        state = torch.load(fold["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        for corpus, loader in data.val_dataloader().items():
            inputs, targets, observed = collect(loader, model)
            with torch.no_grad():
                intact_prediction = (
                    model(type("Batch", (), {"inputs": inputs})()).preds > 0
                ).long()
            intact.append(
                {
                    "fold": fold["fold"],
                    "corpus": corpus,
                    "uar": uar(intact_prediction, targets, observed),
                }
            )
            for seed in range(100, 110):
                generator = torch.Generator().manual_seed(seed)
                order = torch.randperm(len(targets), generator=generator)
                shuffled = dict(inputs)
                shuffled["text"] = inputs["text"][order]
                with torch.no_grad():
                    prediction = (
                        model(type("Batch", (), {"inputs": shuffled})()).preds > 0
                    ).long()
                permuted.append(
                    {
                        "fold": fold["fold"],
                        "corpus": corpus,
                        "seed": seed,
                        "uar": uar(prediction, targets, observed),
                    }
                )
    intact_mean = statistics.mean(row["uar"] for row in intact)
    permuted_means = [
        statistics.mean(row["uar"] for row in permuted if row["seed"] == seed)
        for seed in range(100, 110)
    ]
    payload = {
        "winner": {
            key: winner[key]
            for key in ("model", "loss", "overall_val_uar_mean", "overall_val_uar_sd")
        },
        "matched_av_control": {
            "val_overall_uar_mean": 0.8346082324107817,
            "test_overall_uar_mean": 0.808897552543084,
        },
        "intact_validation_uar_mean": intact_mean,
        "permuted_text_validation_uar_mean": statistics.mean(permuted_means),
        "permuted_text_validation_uar_sd": statistics.stdev(permuted_means),
        "permutation_difference": statistics.mean(permuted_means) - intact_mean,
        "permutation_seeds": list(range(100, 110)),
        "intact_by_fold_corpus": intact,
        "permuted_by_fold_corpus_seed": permuted,
        "note": "H2 uses a direct trimodal token; text-disabled internal AV inference was not added because H2 has no separate AV branch.",
    }
    (REPORT / "text_contribution.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "intact_validation_uar_mean",
                    "permuted_text_validation_uar_mean",
                    "permutation_difference",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
