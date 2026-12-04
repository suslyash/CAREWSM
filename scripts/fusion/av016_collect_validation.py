"""Collect AV-016 Validation evidence and apply Epoch-0 protection."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs/fusion/av016"
OUT = ROOT / "reports/av016"
CONFIGS = {
    f"H{i}": ROOT / f"configs/fusion/av016/h{i}__fold{{fold}}.yaml" for i in range(1, 4)
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_dirs() -> dict[tuple[str, int], Path]:
    found: dict[tuple[str, int], Path] = {}
    pattern = re.compile(r"(h[123])__fold([0-4])_2026_")
    for path in sorted(LOG.iterdir()):
        match = pattern.match(path.name)
        if (
            match
            and (path / "summary.txt").is_file()
            and (path / "epoch0_validation.json").is_file()
        ):
            key = (match.group(1).upper(), int(match.group(2)))
            found[key] = path
    return found


def parse_summary(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    directories = run_dirs()
    if len(directories) != 15:
        raise RuntimeError(
            f"expected 15 completed runs with Epoch-0 evidence, found {len(directories)}"
        )
    selected, rows, epoch_metrics, epoch0 = [], [], [], []
    dropout = []
    for (configuration, fold), run_dir in sorted(directories.items()):
        config = CONFIGS[configuration].with_name(
            CONFIGS[configuration].name.format(fold=fold)
        )
        summary = parse_summary(run_dir / "summary.txt")
        for row in summary:
            epoch_metrics.append({"configuration": configuration, "fold": fold, **row})
        trained = max(
            summary, key=lambda row: float(row["val_mean_corpora_tasks_macro_recall"])
        )
        trained_epoch = int(trained["epoch"])
        checkpoints = sorted(
            (run_dir / "checkpoints").glob(f"epoch={trained_epoch}_*.pt")
        )
        if not checkpoints:
            raise RuntimeError(
                f"missing trained checkpoint: {run_dir} epoch {trained_epoch}"
            )
        epoch0_payload = json.loads((run_dir / "epoch0_validation.json").read_text())
        epoch0_uar = float(epoch0_payload["overall_val_uar"])
        trained_uar = float(trained["val_mean_corpora_tasks_macro_recall"])
        use_epoch0 = epoch0_uar >= trained_uar
        chosen = Path(epoch0_payload["checkpoint"]) if use_epoch0 else checkpoints[0]
        chosen = chosen if chosen.is_absolute() else ROOT / chosen
        result = {
            "configuration": configuration,
            "fold": fold,
            "best_trained_epoch": trained_epoch,
            "best_trained_checkpoint": str(checkpoints[0].relative_to(ROOT)),
            "best_trained_checkpoint_sha256": sha256(checkpoints[0]),
            "best_trained_val_uar": trained_uar,
            "epoch0_checkpoint": str(
                (ROOT / epoch0_payload["checkpoint"]).relative_to(ROOT)
            ),
            "epoch0_checkpoint_sha256": sha256(ROOT / epoch0_payload["checkpoint"]),
            "epoch0_val_uar": epoch0_uar,
            "selected_checkpoint": str(chosen.relative_to(ROOT)),
            "selected_checkpoint_sha256": sha256(chosen),
            "selected_epoch": 0 if use_epoch0 else trained_epoch,
            "selection_reason": (
                "epoch0_audio_anchor_protection"
                if use_epoch0
                else "best_trained_validation_uar"
            ),
            "metrics": trained,
            "config": str(config.relative_to(ROOT)),
            "config_sha256": sha256(config),
        }
        selected.append(result)
        if use_epoch0:
            selected_metrics = {}
            for key, value in epoch0_payload["metrics"].items():
                if key.startswith("val_"):
                    selected_metrics[key.replace("/", "_")] = value
            selected_metrics["val_mean_corpora_tasks_macro_recall"] = epoch0_uar
            for task in ("depression", "parkinson"):
                for metric in (
                    "macro_f1",
                    "weighted_f1",
                    "macro_recall",
                    "weighted_recall",
                    "patient_recall",
                    "healthy_recall",
                ):
                    care = selected_metrics[f"val_care_{task}_{metric}"]
                    wsm = selected_metrics[f"val_wsm_{task}_{metric}"]
                    selected_metrics[f"val_mean_corpora_{task}_{metric}"] = (
                        care + wsm
                    ) / 2
            for metric in (
                "macro_f1",
                "weighted_f1",
                "macro_recall",
                "weighted_recall",
                "patient_recall",
                "healthy_recall",
            ):
                selected_metrics[f"val_mean_corpora_tasks_{metric}"] = (
                    sum(
                        selected_metrics[f"val_mean_corpora_{task}_{metric}"]
                        for task in ("depression", "parkinson")
                    )
                    / 2
                )
        else:
            selected_metrics = {
                k: float(v) for k, v in trained.items() if k.startswith("val_")
            }
        rows.append(
            {
                "configuration": configuration,
                "fold": fold,
                "selected_epoch": result["selected_epoch"],
                "overall_val_uar": epoch0_uar if use_epoch0 else trained_uar,
                **selected_metrics,
            }
        )
        epoch0.append({"configuration": configuration, "fold": fold, **epoch0_payload})
        stat_path = run_dir / "dropout_statistics.json"
        if stat_path.is_file():
            stat = json.loads(stat_path.read_text())
        elif configuration == "H1":
            samples = sum(int(row.get("train_train_num_samples", 0)) for row in summary)
            stat = {
                "samples": samples,
                "audio_dropped": 0,
                "video_dropped": 0,
                "text_dropped": 0,
                "audio_rate": 0.0,
                "video_rate": 0.0,
                "text_rate": 0.0,
                "status": "derived_zero_probability",
            }
        else:
            stat = {"status": "missing"}
        dropout.append({"configuration": configuration, "fold": fold, **stat})
    with (OUT / "validation_results.csv").open("w", newline="") as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "validation_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "configuration",
                "overall_val_uar_mean",
                "overall_val_uar_sd",
                "folds",
                "epoch0_fallbacks",
            ]
        )
        for configuration in ("H1", "H2", "H3"):
            values = [
                r["overall_val_uar"]
                for r in rows
                if r["configuration"] == configuration
            ]
            writer.writerow(
                [
                    configuration,
                    statistics.mean(values),
                    statistics.stdev(values),
                    len(values),
                    sum(
                        r["selected_epoch"] == 0
                        for r in rows
                        if r["configuration"] == configuration
                    ),
                ]
            )
    (OUT / "checkpoint_selection.json").write_text(
        json.dumps(selected, indent=2) + "\n"
    )
    (OUT / "selected_winners.json").write_text(json.dumps(selected, indent=2) + "\n")
    (OUT / "epoch0_validation.json").write_text(json.dumps(epoch0, indent=2) + "\n")
    with (OUT / "epoch_metrics.csv").open("w", newline="") as handle:
        fieldnames = list(epoch_metrics[0])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(epoch_metrics)
    (OUT / "dropout_statistics.json").write_text(json.dumps(dropout, indent=2) + "\n")
    print(
        json.dumps(
            {
                c: [
                    statistics.mean(
                        [r["overall_val_uar"] for r in rows if r["configuration"] == c]
                    ),
                    statistics.stdev(
                        [r["overall_val_uar"] for r in rows if r["configuration"] == c]
                    ),
                ]
                for c in ("H1", "H2", "H3")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
