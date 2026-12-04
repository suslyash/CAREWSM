"""Write the AV-013 human-readable report and required ledgers."""

import csv
import json
from pathlib import Path

import yaml
from fusion.data.carewsm_trimodal_datamodule import CAREWSMTrimodalDataModule

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/av013"


def main() -> None:
    selected = json.loads((REPORT / "selected_winners.json").read_text())
    final = json.loads((REPORT / "final_test.json").read_text())
    av012 = json.loads(
        (ROOT / "reports/av012_feature_anchor/final_test.json").read_text()
    )
    summary = final["summary"]
    winner = selected["winner"]
    final_winner = final["winner"]
    rows = []
    for candidate in selected["candidates"]:
        rows.append(candidate)
    with (REPORT / "validation_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fold_rows = []
    for fold in winner["folds"]:
        fold_rows.append(
            {
                "model": winner["model"],
                "loss": winner["loss"],
                "fold": fold["fold"],
                "selected_epoch": fold["selected_epoch"],
                "selected_val_monitor": fold["selected_val_monitor"],
                "val_overall_uar": fold["overall_val_uar"],
                "test_overall_uar": fold.get("overall_test_uar", ""),
                "checkpoint": fold["checkpoint"],
                "checkpoint_sha256": fold["checkpoint_sha256"],
            }
        )
    with (REPORT / "validation_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    with (REPORT / "cohort_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "fold",
                "train",
                "val_care",
                "val_wsm",
                "test_care",
                "test_wsm",
            ],
        )
        writer.writeheader()
        for fold in range(5):
            config = yaml.safe_load(
                (
                    ROOT / "configs/fusion/av013" / f"avt__h2__l1__fold{fold}.yaml"
                ).read_text()
            )
            params = config["data"]["params"]
            counts = {
                name: len(records)
                for name, records in CAREWSMTrimodalDataModule(**params).views.items()
            }
            writer.writerow({"fold": fold, **counts})
    with (REPORT / "run_ledger.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "loss",
                "fold",
                "selected_epoch",
                "checkpoint",
                "checkpoint_sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(
            {key: row[key] for key in writer.fieldnames} for row in fold_rows
        )
    text = json.loads((REPORT / "text_contribution.json").read_text())
    paired_val = [
        new["overall_val_uar"] - old["val_overall_uar"]
        for old, new in zip(av012["folds"], winner["folds"])
    ]
    paired_test = [
        new["overall_test_uar"] - old["test_overall_uar"]
        for old, new in zip(av012["folds"], final_winner["folds"])
    ]
    lines = [
        "# AV-013 Hierarchical Task-Specific Audio-Video-Text Residual Fusion",
        "",
        "## Implementation",
        "",
        "H1 uses the AV-012 Feature Anchor AV branch followed by task-specific feature-level text residuals. H2 uses three feature tokens with task-specific attention queries. H3 adds bounded stored-logit reliability inputs to the H1 text gate. All models consume stored feature-file logits and never load unimodal or AV checkpoints.",
        "",
        "## Matrix and selection",
        "",
        "Completed **30/30** runs: H1/H2/H3 × L1/L2 × five fixed folds. Selection used only five-fold Validation Overall UAR.",
        f"Winner: **{winner['model'].upper()} + {winner['loss'].upper()}**, VAL Overall UAR {winner['overall_val_uar_mean'] * 100:.2f} ± {winner['overall_val_uar_sd'] * 100:.2f}%.",
        "",
        "| Model | VAL Overall UAR | TEST Overall UAR |",
        "|---|---:|---:|",
        "| AV-012 matched AV control | 83.46 ± 4.34% | 80.89 ± 1.63% |",
        f"| AV-013 winner ({winner['model'].upper()} + {winner['loss'].upper()}) | {summary['val_overall_uar_mean'] * 100:.2f} ± {summary['val_overall_uar_sd'] * 100:.2f}% | {summary['test_overall_uar_mean'] * 100:.2f} ± {summary['test_overall_uar_sd'] * 100:.2f}% |",
        "",
        "The 82% TEST objective was **not achieved**. The AVT winner also did not exceed the matched AV control on validation.",
        f"Paired fold differences versus AV-012 were {sum(paired_val) / len(paired_val) * 100:+.2f} percentage points on VAL and {sum(paired_test) / len(paired_test) * 100:+.2f} percentage points on TEST.",
        "",
        "## Winner corpus/task TEST UAR",
        "",
        "| Component | UAR mean ± SD |",
        "|---|---:|",
    ]
    for component in (
        "care/depression",
        "care/parkinson",
        "wsm/depression",
        "wsm/parkinson",
    ):
        lines.append(
            f"| {component} | {summary[f'test_{component}/macro_recall_mean'] * 100:.2f} ± {summary[f'test_{component}/macro_recall_sd'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Text diagnostics",
            "",
            f"Ten fixed text permutations (seeds 100–109) gave {text['permuted_text_validation_uar_mean'] * 100:.2f} ± {text['permuted_text_validation_uar_sd'] * 100:.2f}% UAR versus intact {text['intact_validation_uar_mean'] * 100:.2f}%; permutation difference was {text['permutation_difference'] * 100:+.3f} percentage points.",
            "The selected H2 model has no separate AV sub-branch, so the H1/H3 internal-AV residual ablation and gate diagnostics were not applicable.",
            "",
            "## Limitations",
            "",
            "Results remain exploratory; upstream supervised feature provenance is UNKNOWN/BLOCKED. No clinical-validity or causal text-contribution claim is made.",
            "",
        ]
    )
    (REPORT / "FINAL_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
