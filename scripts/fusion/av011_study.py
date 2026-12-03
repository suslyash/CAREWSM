"""Generate and run the validation-first AV-011 audio-anchored study."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path

import yaml

from collect_results import checkpoint, sha256, write_csv

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av011"
RUNTIME = ROOT / "logs/fusion/av011"
REPORTS = ROOT / "reports/av011"
SOURCES = {"audio": "audio_id2", "video": "video_4", "text": "text_id10"}


def _anchor(run: str) -> Path:
    candidates = sorted(RUNTIME.parent.joinpath("advanced").glob(run + "_*/"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"expected one AV-010 runtime for {run}, found {candidates}")
    selected, _, _, error = checkpoint(candidates[0])
    if error or selected is None:
        raise RuntimeError(f"invalid AV-010 checkpoint for {run}: {error}")
    return selected


def anchors(fold: int) -> dict[str, Path]:
    return {
        "A": _anchor(f"unimodal__A2__fold{fold}"),
        "AT": _anchor(f"token_attention__A2_T10__fold{fold}"),
        "V": _anchor(f"unimodal__V4__fold{fold}"),
    }


def _config(mode: str, kind: str, fold: int, run: str) -> dict:
    is_avt = kind == "AVT"
    modalities = ["audio", "video"] + (["text"] if is_avt else [])
    anchor = anchors(fold)
    use_at_anchor = is_avt and mode in {"e1", "e2", "e3"}
    base = anchor["AT"] if use_at_anchor else anchor["A"]
    base_model = "token_attention" if use_at_anchor else "concat"
    params = {
        "mode": mode,
        "modalities": modalities,
        "dimensions": {"audio": 64, "video": 128, "text": 64},
        "base_checkpoint": str(base),
        "base_modalities": ["audio", "text"] if use_at_anchor else ["audio"],
        "base_dimensions": {"audio": 64, "text": 64} if use_at_anchor else {"audio": 64},
        "base_model": base_model,
        "video_checkpoint": str(anchor["V"]),
        "video_base_modalities": ["video"],
        "video_base_dimensions": {"video": 128},
    }
    return {
        "data": {
            "name": "carewsm_fusion",
            "params": {
                "care_root": "/media/maxim/Databases/CARE",
                "wsm_root": "/media/maxim/Databases/WSM_NEW",
                "manifest": "reports/feature_audit/sample_feature_availability.csv",
                "validity_manifest": "logs/fusion/advanced/audit/availability.csv",
                "fold": fold,
                "modalities": modalities,
                "audio_source": SOURCES["audio"],
                "video_source": SOURCES["video"],
                "text_source": SOURCES["text"],
                "representation_key": "shared_features",
                "extra_representation_keys": {"video": ["depression_features", "pd_features"]},
                "common_cohort": True,
                "strict_test_split": True,
                "batch_size": 32,
                "num_workers": 8,
                "shuffle_train": True,
            },
        },
        "model": {"name": "carewsm_av011_audio_anchored", "params": params},
        "loss": {"name": "carewsm_masked_bce"},
        "metrics": [{"name": "carewsm_masked_multitask_classification"}],
        "optimizer": {"name": "adamw_optimizer", "params": {"lr": 1e-4, "weight_decay": 0.0}},
        "seed": 5,
        "train": {"params": {"collect_cache": True, "device": "cuda", "epochs": 50, "grad_clip_norm": 1.0, "log_every_steps": 100, "mixed_precision": True}},
        "experiment_info": {"params": {"experiment_name": "fusion/av011", "run_name": run, "include_time": False}},
        "callbacks": [] if mode == "e1" else [
            {"name": "carewsm_validation_monitor", "params": {}},
            {"name": "checkpoint_callback", "params": {"filename_template": "epoch={epoch}_{monitor}={value:.4f}.pt", "log_path": "logs", "experiment_name": "fusion/av011", "run_name": run, "mode": "max", "monitor": "val_mean_corpora_tasks/macro_recall", "save_last": True, "save_top_k": 1}},
            {"name": "early_stopping_callback", "params": {"min_delta": 0.0, "mode": "max", "monitor": "val_mean_corpora_tasks/macro_recall", "patience": 7}},
            {"name": "carewsm_summary_callback", "params": {"filename": "summary.txt"}},
        ],
        "logging": [],
    }


def generate() -> None:
    CONFIGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ("AV", "AVT"):
        for mode in ("e1", "e2", "e3", "e4"):
            for fold in range(5):
                run = f"{kind.lower()}__{mode}__fold{fold}"
                path = CONFIGS / f"{run}.yaml"
                path.write_text(yaml.safe_dump(_config(mode, kind, fold, run), sort_keys=False))
                rows.append({"run_name": run, "kind": kind, "mode": mode, "fold": fold, "config": str(path.relative_to(ROOT)), "config_sha256": sha256(path)})
    write_csv(CONFIGS / "manifest.csv", rows, list(rows[0]))
    print("Generated 40 AV-011 configurations")


def check() -> None:
    rows = _rows()
    if len(rows) != 40 or len({row["run_name"] for row in rows}) != 40:
        raise ValueError("AV-011 manifest must contain 40 unique configurations")
    for row in rows:
        path = ROOT / row["config"]
        if sha256(path) != row["config_sha256"]:
            raise ValueError(f"configuration changed: {row['run_name']}")
        config = yaml.safe_load(path.read_text())
        if config["data"]["params"]["strict_test_split"] is not True:
            raise ValueError(f"strict TEST split disabled: {row['run_name']}")
        if not Path(config["model"]["params"]["base_checkpoint"]).is_file():
            raise FileNotFoundError(config["model"]["params"]["base_checkpoint"])
    print("40 AV-011 configurations and frozen anchors validated")


def _rows() -> list[dict[str, str]]:
    with (CONFIGS / "manifest.csv").open() as handle:
        return list(csv.DictReader(handle))


def _trained_checkpoint(run_name: str) -> Path:
    directories = sorted(path for path in RUNTIME.glob(run_name + "_*") if path.is_dir())
    if len(directories) != 1:
        raise FileNotFoundError(f"expected one AV-011 runtime for {run_name}, found {directories}")
    selected, _, _, error = checkpoint(directories[0])
    if error or selected is None:
        raise RuntimeError(f"invalid AV-011 checkpoint for {run_name}: {error}")
    return selected


def _evaluate(config_path: Path, checkpoint_path: Path | None, split: str) -> dict:
    import chimera_plugin
    import torch
    from chimera_ml.core.config import ExperimentConfig
    from chimera_ml.training.builders import BuildContext, build_datamodule, build_loss, build_metrics, build_model, build_train_config
    from chimera_ml.training.trainer import Trainer
    from chimera_ml.utils.seed import define_seed

    chimera_plugin.register()
    cfg = ExperimentConfig.from_yaml(str(config_path))
    define_seed(5)
    context = BuildContext(config=cfg, stage="eval")
    data = build_datamodule(cfg.section("data"), context=context)
    model = build_model(cfg.section("model"), context=context)
    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
    trainer = Trainer(model=model, loss_fn=build_loss(cfg.section("loss"), context=context), optimizer=None, metrics=build_metrics(cfg.get("metrics"), context=context), config=build_train_config(cfg.section("train")), callbacks=[])
    loaders = data.val_dataloader() if split == "val" else data.test_dataloader()
    values = trainer.evaluate(loaders)
    return {key: float(value) for key, value in values.items() if key.startswith(("val_", "test_"))}


def run(kinds: set[str] | None = None, modes: set[str] | None = None, folds: set[int] | None = None) -> None:
    for row in _rows():
        if kinds and row["kind"] not in kinds:
            continue
        if modes and row["mode"] not in modes:
            continue
        if folds and int(row["fold"]) not in folds:
            continue
        result_path = RUNTIME / "results" / f"{row['run_name']}.json"
        if result_path.exists():
            continue
        config_path = ROOT / row["config"]
        RUNTIME.mkdir(parents=True, exist_ok=True)
        if row["mode"] != "e1":
            subprocess.run([str(ROOT / ".venv/bin/chimera-ml"), "train", "-c", str(config_path)], check=True)
            checkpoint_path = _trained_checkpoint(row["run_name"])
        else:
            checkpoint_path = None
        selected_epoch = None
        if checkpoint_path is not None:
            runtime_dirs = sorted(path for path in RUNTIME.glob(row["run_name"] + "_*") if path.is_dir())
            _, selected_epoch, _, _ = checkpoint(runtime_dirs[0])
        result = _evaluate(config_path, checkpoint_path, "val")
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps({"row": row, "checkpoint": str(checkpoint_path) if checkpoint_path else None, "checkpoint_sha256": sha256(checkpoint_path) if checkpoint_path else None, "selected_epoch": selected_epoch, "metrics": result}, indent=2) + "\n")


def validate() -> None:
    results = []
    for row in _rows():
        path = RUNTIME / "results" / f"{row['run_name']}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text())
        metrics = payload["metrics"]
        components = [metrics[f"{name}/macro_recall"] for name in ("val_care/depression", "val_care/parkinson", "val_wsm/depression", "val_wsm/parkinson")]
        results.append({**row, "overall_val_uar": sum(components) / 4, "checkpoint": payload["checkpoint"], "checkpoint_sha256": payload["checkpoint_sha256"], "selected_epoch": payload["selected_epoch"]})
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_csv(REPORTS / "validation_results.csv", results, list(results[0]))
    summaries = []
    for kind in ("AV", "AVT"):
        for mode in ("e1", "e2", "e3", "e4"):
            group = [row for row in results if row["kind"] == kind and row["mode"] == mode]
            summary = {"kind": kind, "mode": mode}
            values = [float(row["overall_val_uar"]) for row in group]
            summary["overall_val_uar_mean"] = statistics.mean(values)
            summary["overall_val_uar_sd"] = statistics.stdev(values)
            for component in ("val_care/depression", "val_care/parkinson", "val_wsm/depression", "val_wsm/parkinson"):
                values = [
                    float(json.loads((RUNTIME / "results" / f"{item['run_name']}.json").read_text())["metrics"][component + "/macro_recall"])
                    for item in group
                ]
                summary[component.replace("/", "_")] = statistics.mean(values)
            summaries.append(summary)
    write_csv(REPORTS / "validation_summary.csv", summaries, list(summaries[0]))
    winners = {}
    for kind in ("AV", "AVT"):
        candidates = [row for row in summaries if row["kind"] == kind]
        winner = max(candidates, key=lambda row: (float(row["overall_val_uar_mean"]), -int(row["mode"].removeprefix("e"))))
        winner_rows = [row for row in results if row["kind"] == kind and row["mode"] == winner["mode"]]
        winners[kind] = {"kind": kind, "mode": winner["mode"], "overall_val_uar_mean": winner["overall_val_uar_mean"], "overall_val_uar_sd": winner["overall_val_uar_sd"], "folds": winner_rows}
    (REPORTS / "selected_winners.json").write_text(json.dumps({"selection": "validation_only", "winners": winners}, indent=2) + "\n")
    print("Validation winners fixed in reports/av011/selected_winners.json")


def final_test() -> None:
    winners = json.loads((REPORTS / "selected_winners.json").read_text())["winners"]
    output = {}
    for kind, winner in winners.items():
        fold_metrics = []
        for fold in winner["folds"]:
            config_path = ROOT / fold["config"]
            if sha256(config_path) != fold["config_sha256"]:
                raise ValueError(f"winner configuration changed: {fold['run_name']}")
            if fold["checkpoint"] and sha256(Path(fold["checkpoint"])) != fold["checkpoint_sha256"]:
                raise ValueError(f"winner checkpoint changed: {fold['run_name']}")
            fold_metrics.append(_evaluate(config_path, Path(fold["checkpoint"]) if fold["checkpoint"] else None, "test"))
        aggregate = {}
        for key in fold_metrics[0]:
            values = [metrics[key] for metrics in fold_metrics]
            aggregate[key + "_mean"] = statistics.mean(values)
            aggregate[key + "_sd"] = statistics.stdev(values)
        components = [aggregate[f"test_{name}/macro_recall_mean"] for name in ("care/depression", "care/parkinson", "wsm/depression", "wsm/parkinson")]
        output[kind] = {"configuration": winner, "overall_test_uar": statistics.mean(components), "target": 0.72 if kind == "AV" else 0.82, "target_reached": statistics.mean(components) >= (0.72 if kind == "AV" else 0.82), "metrics": aggregate}
    (REPORTS / "final_test.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("generate", "check", "run", "validate", "final-test"))
    parser.add_argument("--kinds", nargs="+", choices=("AV", "AVT"))
    parser.add_argument("--modes", nargs="+", choices=("e1", "e2", "e3", "e4"))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5))
    args = parser.parse_args()
    if args.action == "run":
        run(set(args.kinds or ()), set(args.modes or ()), set(args.folds or ()))
    else:
        {"generate": generate, "check": check, "validate": validate, "final-test": final_test}[args.action]()


if __name__ == "__main__":
    main()
