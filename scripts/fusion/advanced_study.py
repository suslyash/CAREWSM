"""Generate, validate and resume the fixed 355-run AV-010 study."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import time
from itertools import combinations, product
from pathlib import Path

import yaml

from collect_results import (
    atomic_write,
    checkpoint,
    mlflow_ids,
    sha256,
    write_csv,
)
from generate_sweep import SOURCES, config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/advanced"
RUNTIME = ROOT / "logs/fusion/advanced"
REPORTS = ROOT / "reports/av_advanced_fusion"
VALIDITY = RUNTIME / "audit/availability.csv"
MODELS = {
    "text_guided": "carewsm_advanced_text_guided",
    "token_attention": "carewsm_modality_token_attention",
    "shared_private": "carewsm_advanced_shared_private",
    "concat": "carewsm_fusion_concat_control",
    "unimodal": "carewsm_fusion_concat_control",
}


def generate():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for architecture, model in MODELS.items():
        sizes = (1,) if architecture == "unimodal" else (2, 3)
        for size in sizes:
            for modalities in combinations(SOURCES, size):
                if architecture == "text_guided" and "text" not in modalities:
                    continue
                for sources in product(*(SOURCES[m] for m in modalities)):
                    selected = dict(zip(modalities, sources))
                    tokens = [
                        m[0].upper() + s.split("_")[-1].removeprefix("id")
                        for m, s in selected.items()
                    ]
                    for fold in range(5):
                        run = f"{architecture}__{'_'.join(tokens)}__fold{fold}"
                        cfg = config(model, modalities, selected, fold, run)
                        cfg["data"]["params"].update(
                            common_cohort=True,
                            validity_manifest=str(VALIDITY.relative_to(ROOT)),
                        )
                        if architecture == "token_attention":
                            cfg["model"]["params"]["num_heads"] = 4
                        cfg["experiment_info"]["params"][
                            "experiment_name"
                        ] = "fusion/advanced"
                        for component in cfg["callbacks"] + cfg["logging"]:
                            params = component.get("params", {})
                            if "log_path" in params:
                                params["log_path"] = "logs"
                            if "experiment_name" in params:
                                params["experiment_name"] = "fusion/advanced"
                            if "tracking_uri" in params:
                                params["tracking_uri"] = (
                                    "sqlite:///logs/fusion/advanced/mlflow.db"
                                )
                        path = CONFIGS / f"{run}.yaml"
                        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                        rows.append(
                            {
                                "run_name": run,
                                "architecture": architecture,
                                "fold": fold,
                                "features": "+".join(sources),
                                "config": str(path.relative_to(ROOT)),
                                "config_sha256": sha256(path),
                            }
                        )
    assert len(rows) == len({r["run_name"] for r in rows}) == 355
    write_csv(CONFIGS / "manifest.csv", rows, list(rows[0]))
    print(
        "Generated 355 fold-runs: 70 text-guided, 85 attention, 85 shared/private, 85 concat, 30 unimodal"
    )


def matrix():
    with (CONFIGS / "manifest.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 355 or len({row["run_name"] for row in rows}) != 355:
        raise ValueError("Expected exactly 355 unique fold-runs")
    for row in rows:
        if sha256(ROOT / row["config"]) != row["config_sha256"]:
            raise ValueError(f"Changed config: {row['run_name']}")
    return rows


def check():
    import chimera_plugin
    from chimera_ml.core.config import ExperimentConfig
    from chimera_ml.training.builders import BuildContext, build_model

    chimera_plugin.register()
    counts = {}
    for row in matrix():
        cfg = ExperimentConfig.from_yaml(str(ROOT / row["config"]))
        errors = cfg.validate(require_experiment_name=True)
        if errors:
            raise ValueError(errors)
        model = build_model(
            cfg.section("model"), context=BuildContext(config=cfg, stage="eval")
        )
        counts[row["run_name"].split("__fold")[0]] = sum(
            p.numel() for p in model.parameters()
        )
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_csv(
        REPORTS / "model_capacity.csv",
        [{"configuration": k, "parameters": v} for k, v in counts.items()],
        ["configuration", "parameters"],
    )
    print("355 configs validated and instantiated through Chimera registry")


def runtime(run):
    candidates = sorted(
        p
        for p in RUNTIME.glob(run + "*")
        if p.is_dir() and (p.name == run or p.name.startswith(run + "_"))
    )
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous runtime for {run}")
    return candidates[0] if candidates else None


def trained(directory):
    if directory is None:
        return False
    log = directory / "train.log"
    summary = directory / "summary.txt"
    if (
        not log.is_file()
        or "Training complete" not in log.read_text()
        or not summary.is_file()
    ):
        return False
    _, epoch, monitor, error = checkpoint(directory)
    if error:
        return False
    with summary.open() as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    selected = [r for r in rows if r["epoch"] == str(epoch)]
    if len(selected) != 1:
        return False
    values = [float(r["val_mean_corpora_tasks_macro_recall"]) for r in rows]
    value = float(selected[0]["val_mean_corpora_tasks_macro_recall"])
    return abs(value - monitor) <= 0.0001 and value >= max(values) - 0.0001


def identity(row):
    return {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "config_sha256": row["config_sha256"],
        "audit_sha256": sha256(RUNTIME / "audit/audit.json"),
        "validity_sha256": sha256(VALIDITY),
        "run_name": row["run_name"],
        "fold": int(row["fold"]),
        "features": row["features"],
        "seed": 5,
        "provenance": "UNKNOWN: exploratory only",
    }


def run():
    """Resume at fold boundaries; preserve failed attempts rather than overwrite."""
    import torch
    from report_advanced import evaluate_selected

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the authorized matrix")
    if subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "src",
            "scripts",
            "configs",
            "pyproject.toml",
        ],
        text=True,
    ).strip():
        raise RuntimeError("Commit source/configs before training")
    rows = matrix()
    audit = json.loads((RUNTIME / "audit/audit.json").read_text())
    if audit["availability_sha256"] != sha256(VALIDITY):
        raise ValueError("Availability manifest differs from the audit")
    params = yaml.safe_load((ROOT / rows[0]["config"]).read_text())["data"]["params"]
    for name, digest in audit["split_sha256"].items():
        if name == "target_manifest":
            path = Path(params["manifest"])
        else:
            corpus, relative = name.split("/", 1)
            path = Path(params[f"{corpus.lower()}_root"]) / relative
        if sha256(path) != digest:
            raise ValueError(f"Source split/target metadata changed: {name}")
    study_identity = identity(rows[0])
    launcher = RUNTIME / "launcher"
    launcher.mkdir(parents=True, exist_ok=True)
    with (launcher / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = {}
        ledger_path = RUNTIME / "run_ledger.csv"
        if ledger_path.exists():
            with ledger_path.open() as handle:
                previous = {r["run_name"]: r for r in csv.DictReader(handle)}
        ledger = [
            previous.get(row["run_name"], {**row, "status": "PENDING", "error": ""})
            for row in rows
        ]
        fields = list(rows[0]) + ["status", "error"]
        write_csv(ledger_path, ledger, fields)
        for row, status in zip(rows, ledger):
            run_name = row["run_name"]
            record_path = launcher / f"{run_name}.json"
            expected = {
                **study_identity,
                "run_name": run_name,
                "config_sha256": row["config_sha256"],
                "fold": int(row["fold"]),
                "features": row["features"],
            }
            if record_path.exists():
                old = json.loads(record_path.read_text())
                if old != expected:
                    raise ValueError(
                        f"Identity changed for {run_name}; use the original checkout/audit"
                    )
            directory = runtime(run_name)
            if directory is not None and not record_path.exists():
                raise ValueError(f"Unattributed existing runtime: {run_name}")
            atomic_write(record_path, json.dumps(expected, indent=2) + "\n")
            result_path = launcher / f"{run_name}.results.json"
            if trained(directory) and result_path.exists():
                result = json.loads(result_path.read_text())
                selected, _, _, _ = checkpoint(directory)
                if (
                    result["checkpoint_sha256"] != sha256(selected)
                    or result["identity"] != expected
                ):
                    raise ValueError(f"Result identity changed: {run_name}")
                status.update(status="COMPLETED", error="")
                write_csv(ledger_path, ledger, fields)
                continue
            status.update(status="RUNNING", error="")
            write_csv(ledger_path, ledger, fields)
            try:
                if not trained(directory):
                    attempt = str(time.time_ns())
                    if directory is not None:
                        archive = launcher / "incomplete" / f"{run_name}_{attempt}"
                        archive.parent.mkdir(exist_ok=True)
                        shutil.move(str(directory), archive)
                    with (launcher / f"{run_name}_{attempt}.log").open("w") as output:
                        subprocess.run(
                            [
                                str(ROOT / ".venv/bin/chimera-ml"),
                                "train",
                                "-c",
                                row["config"],
                            ],
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
                    directory = runtime(run_name)
                    if not trained(directory):
                        raise RuntimeError(
                            "Training completion/checkpoint evidence missing"
                        )
                result = evaluate_selected(ROOT / row["config"], directory)
                ids = mlflow_ids(RUNTIME / "mlflow.db")
                if directory.name not in ids:
                    raise RuntimeError("MLflow run ID missing")
                from mlflow.tracking import MlflowClient

                client = MlflowClient(tracking_uri=f"sqlite:///{RUNTIME / 'mlflow.db'}")
                artifact_uri = client.get_run(ids[directory.name]).info.artifact_uri
                result.update(
                    identity=expected,
                    mlflow_run_id=ids[directory.name],
                    mlflow_artifact_uri=artifact_uri,
                )
                atomic_write(result_path, json.dumps(result, indent=2) + "\n")
                status.update(status="COMPLETED", error="")
            except (Exception, KeyboardInterrupt) as exc:
                status.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
                write_csv(ledger_path, ledger, fields)
                raise
            write_csv(ledger_path, ledger, fields)
            print(f"COMPLETED {run_name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("generate", "check", "audit", "run", "report")
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.action == "audit":
        from audit_advanced import audit

        audit()
    elif args.action == "report":
        from report_advanced import report

        report()
    else:
        {"generate": generate, "check": check, "run": run}[args.action]()


if __name__ == "__main__":
    main()
