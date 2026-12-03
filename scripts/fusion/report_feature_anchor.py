"""Freeze validation winners and evaluate the AV-012 feature-anchor folds."""

import json
import statistics
from pathlib import Path

from av012_study import evaluate
from collect_results import checkpoint, sha256

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av012_feature_anchor"
RUNTIME = ROOT / "logs/fusion/av012_feature_anchor"
REPORT = ROOT / "reports/av012_feature_anchor"
COMPONENTS = ("care/depression", "care/parkinson", "wsm/depression", "wsm/parkinson")
METRICS = ("macro_f1", "weighted_f1", "macro_recall", "weighted_recall", "patient_recall", "healthy_recall")


def one_fold(fold: int) -> dict:
    name = f"av__m2__l1__fold{fold}"
    runtimes = sorted(path for path in RUNTIME.glob(name + "_*") if path.is_dir())
    if len(runtimes) != 1:
        raise RuntimeError(f"expected one runtime for {name}, found {runtimes}")
    selected, epoch, monitor, error = checkpoint(runtimes[0])
    if error or selected is None:
        raise RuntimeError(f"{name}: {error}")
    config = CONFIGS / f"{name}.yaml"
    val = evaluate(config, selected, "val")
    test = evaluate(config, selected, "test")
    return {
        "fold": fold,
        "config": str(config.relative_to(ROOT)),
        "config_sha256": sha256(config),
        "checkpoint": str(selected),
        "checkpoint_sha256": sha256(selected),
        "selected_epoch": epoch,
        "selected_val_monitor": monitor,
        "val": val,
        "test": test,
    }


def overall(values: dict, split: str) -> float:
    return statistics.mean(values[f"{split}_{component}/macro_recall"] for component in COMPONENTS)


def main() -> None:
    folds = [one_fold(fold) for fold in range(5)]
    for row in folds:
        row["val_overall_uar"] = overall(row["val"], "val")
        row["test_overall_uar"] = overall(row["test"], "test")
    summary = {}
    for split in ("val", "test"):
        summary[f"{split}_overall_uar_mean"] = statistics.mean(row[f"{split}_overall_uar"] for row in folds)
        summary[f"{split}_overall_uar_sd"] = statistics.stdev(row[f"{split}_overall_uar"] for row in folds)
        for component in COMPONENTS:
            for metric in METRICS:
                key = f"{split}_{component}/{metric}"
                values = [row[split][key] for row in folds]
                summary[f"{key}_mean"] = statistics.mean(values)
                summary[f"{key}_sd"] = statistics.stdev(values)
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "selected_winners.json").write_text(json.dumps({"selection": "validation_only", "folds": folds}, indent=2) + "\n")
    (REPORT / "final_test.json").write_text(json.dumps({"summary": summary, "folds": folds}, indent=2) + "\n")
    lines = [
        "# AV-012 Feature Anchor Final Report",
        "",
        "The M2 attention block consumes Audio `shared_features` and Video `shared_features`; its raw anchor is the stored `audio_id2.logits` array. No unimodal checkpoint is loaded or called.",
        "",
        "## Results",
        "",
        "| Model | VAL Overall UAR ± SD | TEST Overall UAR ± SD |",
        "|---|---:|---:|",
        f"| Original AV-012 M2 + L1 | 82.68 ± 3.89% | 80.76 ± 1.55% |",
        f"| New M2 + L1, stored Audio logits | {summary['val_overall_uar_mean'] * 100:.2f} ± {summary['val_overall_uar_sd'] * 100:.2f}% | {summary['test_overall_uar_mean'] * 100:.2f} ± {summary['test_overall_uar_sd'] * 100:.2f}% |",
        "",
        "## Validation and TEST corpus/task UAR",
        "",
        "| Component | VAL mean ± SD | TEST mean ± SD |",
        "|---|---:|---:|",
    ]
    for component in COMPONENTS:
        lines.append(
            f"| {component} | {summary[f'val_{component}/macro_recall_mean'] * 100:.2f} ± {summary[f'val_{component}/macro_recall_sd'] * 100:.2f}% | {summary[f'test_{component}/macro_recall_mean'] * 100:.2f} ± {summary[f'test_{component}/macro_recall_sd'] * 100:.2f}% |"
        )
    lines += ["", "Selected epochs, config hashes, checkpoint hashes, all six metrics, and fold-level outputs are in `selected_winners.json` and `final_test.json`.", ""]
    (REPORT / "FINAL_REPORT.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
