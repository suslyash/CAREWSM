"""Freeze fivefold Validation selection before separate final TEST evaluation."""

import argparse
import json
import statistics
from pathlib import Path

from av012_study import evaluate
from collect_results import atomic_write, checkpoint, sha256

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av012_feature_anchor"
RUNTIME = ROOT / "logs/fusion/av012_feature_anchor"
REPORT = ROOT / "reports/av012_feature_anchor"
COMPONENTS = ("care/depression", "care/parkinson", "wsm/depression", "wsm/parkinson")
METRICS = (
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "weighted_recall",
    "patient_recall",
    "healthy_recall",
)


def overall(values: dict, split: str) -> float:
    return statistics.mean(
        values[f"{split}_{component}/macro_recall"] for component in COMPONENTS
    )


def validate() -> None:
    """Select checkpoints and persist VAL-only evidence; never evaluate TEST."""
    rows = []
    for fold in range(5):
        name = f"av__m2__l1__fold{fold}"
        runtimes = sorted(path for path in RUNTIME.glob(name + "_*") if path.is_dir())
        if len(runtimes) != 1:
            raise RuntimeError(f"expected one runtime for {name}, found {runtimes}")
        selected, epoch, monitor, error = checkpoint(runtimes[0])
        if error or selected is None:
            raise RuntimeError(f"{name}: {error}")
        config = CONFIGS / f"{name}.yaml"
        metrics = evaluate(config, selected, "val")
        rows.append(
            {
                "fold": fold,
                "config": str(config.relative_to(ROOT)),
                "config_sha256": sha256(config),
                "checkpoint": str(selected),
                "checkpoint_sha256": sha256(selected),
                "selected_epoch": epoch,
                "selected_val_monitor": monitor,
                "val": metrics,
                "val_overall_uar": overall(metrics, "val"),
            }
        )
    REPORT.mkdir(parents=True, exist_ok=True)
    atomic_write(
        REPORT / "selected_winners.json",
        json.dumps({"selection": "validation_only", "folds": rows}, indent=2) + "\n",
    )
    print("Frozen fivefold VAL-only selection in selected_winners.json")


def final_test() -> None:
    """Evaluate TEST only for the already fixed fivefold VAL selection."""
    manifest = REPORT / "selected_winners.json"
    if not manifest.exists():
        raise FileNotFoundError("Run 'validate' before 'final-test'")
    selection = json.loads(manifest.read_text())
    rows = selection["folds"]
    if selection["selection"] != "validation_only" or len(rows) != 5:
        raise ValueError("invalid VAL selection manifest")

    folds = []
    for row in rows:
        config = ROOT / row["config"]
        selected = Path(row["checkpoint"])
        if sha256(config) != row["config_sha256"]:
            raise ValueError(f"config changed after selection: fold {row['fold']}")
        if sha256(selected) != row["checkpoint_sha256"]:
            raise ValueError(f"checkpoint changed after selection: fold {row['fold']}")
        test = evaluate(config, selected, "test")
        folds.append(
            {
                **row,
                "test": test,
                "test_overall_uar": overall(test, "test"),
            }
        )

    summary = {}
    for split in ("val", "test"):
        scores = [row[f"{split}_overall_uar"] for row in folds]
        summary[f"{split}_overall_uar_mean"] = statistics.mean(scores)
        summary[f"{split}_overall_uar_sd"] = statistics.stdev(scores)
        for component in COMPONENTS:
            for metric in METRICS:
                key = f"{split}_{component}/{metric}"
                values = [row[split][key] for row in folds]
                summary[f"{key}_mean"] = statistics.mean(values)
                summary[f"{key}_sd"] = statistics.stdev(values)

    atomic_write(
        REPORT / "final_test.json",
        json.dumps({"summary": summary, "folds": folds}, indent=2) + "\n",
    )
    lines = [
        "# AV-012 Feature Anchor Final Report",
        "",
        "The M2 attention block consumes Audio `shared_features` and Video `shared_features`; its raw anchor is the stored `audio_id2.logits` array. No unimodal checkpoint is loaded or called.",
        "",
        "## Evaluation provenance",
        "",
        "The original run selected checkpoints using VAL, but its reporting script wrote the selection manifest only after calculating TEST. This reporting error was corrected retrospectively; no new model training or TEST run was performed for the correction. Future runs must call `validate` before `final-test`.",
        "",
        "## Results",
        "",
        "| Model | VAL Overall UAR ± SD | TEST Overall UAR ± SD |",
        "|---|---:|---:|",
        "| Original AV-012 M2 + L1 | 82.68 ± 3.89% | 80.76 ± 1.55% |",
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
    lines += [
        "",
        "Selected epochs, config hashes, checkpoint hashes, all six metrics, and fold-level outputs are in `selected_winners.json` and `final_test.json`.",
        "",
    ]
    atomic_write(REPORT / "FINAL_REPORT.md", "\n".join(lines))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("validate", "final-test"))
    args = parser.parse_args()
    if args.action == "validate":
        validate()
    else:
        final_test()


if __name__ == "__main__":
    main()
