"""Collect the completed MTL001 matrix into a reproducible report package."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs/fusion/mtl001"
OUT = ROOT / "reports/mtl001"
ARCHITECTURES = {"m1": "FeatureAnchoredM2", "m2": "TrimodalFeatureAnchoredM2", "m3": "VT012FeatureAnchoredM2"}
STRATEGIES = {
    "s1": "equal", "s2": "stch", "s3": "progress", "s4": "ra_stch",
    "s5": "gradnorm", "s6": "pcgrad", "s7": "cagrad", "s8": "dbmtl",
}
PATTERN = re.compile(r"(m[123])__s([1-8])__fold([0-4])_20")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def write_csv(name: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, object]] = []
    epochs: list[dict[str, object]] = []
    epoch0_rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    for run_dir in sorted(LOG.iterdir()):
        match = PATTERN.match(run_dir.name)
        if not match or not (run_dir / "test_result.json").is_file():
            continue
        architecture, strategy_number, fold = match.groups()
        strategy = f"s{strategy_number}"
        summary = read_csv(run_dir / "summary.txt")
        trained = max(summary, key=lambda row: float(row["val_mean_corpora_tasks_macro_recall"]))
        test = json.loads((run_dir / "test_result.json").read_text(encoding="utf-8"))
        epoch0 = json.loads((run_dir / "epoch0_validation.json").read_text(encoding="utf-8"))
        config = ROOT / test["config"]
        selected = {
            "architecture": architecture.upper(),
            "architecture_name": ARCHITECTURES[architecture],
            "strategy": strategy.upper(),
            "strategy_name": STRATEGIES[strategy],
            "fold": int(fold),
            "configuration": test["configuration"],
            "run_directory": test["run_directory"],
            "selected_epoch": int(trained["epoch"]),
            "val_overall_uar": float(trained["val_mean_corpora_tasks_macro_recall"]),
            "test_overall_uar": float(test["test_overall_uar"]),
            "best_checkpoint": test["checkpoint"],
            "checkpoint_sha256": test["checkpoint_sha256"],
            "config_sha256": test["config_sha256"],
            "epoch0_val_overall_uar": float(epoch0["overall_val_uar"]),
            "selection_policy": "best trained epoch by validation-only overall macro recall",
        }
        for key, value in trained.items():
            if key.startswith("val_") or key.startswith("train_"):
                selected[key] = value
        for key, value in test.items():
            if key.startswith("test_"):
                selected[key] = value
        runs.append(selected)
        for row in summary:
            epochs.append({"architecture": architecture.upper(), "strategy": strategy.upper(), "fold": fold, **row})
        epoch0_rows.append({"architecture": architecture.upper(), "strategy": strategy.upper(), "fold": fold, **epoch0})
        diagnostics.append({"architecture": architecture.upper(), "strategy": strategy.upper(), "fold": fold, **{k: v for k, v in trained.items() if k.startswith("mtl_")}})

    if len(runs) != 120:
        raise RuntimeError(f"expected 120 completed runs, found {len(runs)}")
    runs.sort(key=lambda row: (row["architecture"], row["strategy"], row["fold"]))
    write_csv("all_results_by_fold.csv", runs)
    write_csv("run_ledger.csv", [{k: v for k, v in row.items() if k not in {"metrics"}} for row in runs])
    write_csv("provenance_run_ledger.csv", [{"configuration": r["configuration"], "run_directory": r["run_directory"], "config_sha256": r["config_sha256"], "checkpoint": r["best_checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"]} for r in runs])
    write_csv("epoch_metrics.csv", epochs)
    write_csv("mtl_diagnostics.csv", diagnostics)
    write_csv("epoch0_adjusted_summary.csv", epoch0_rows)

    aggregate = []
    for architecture in ("M1", "M2", "M3"):
        for strategy in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            group = [r for r in runs if r["architecture"] == architecture and r["strategy"] == strategy]
            aggregate.append({
                "architecture": architecture, "strategy": strategy,
                "strategy_name": STRATEGIES[strategy.lower()], "folds": len(group),
                "val_overall_uar_mean": statistics.mean(float(r["val_overall_uar"]) for r in group),
                "val_overall_uar_sd": statistics.stdev(float(r["val_overall_uar"]) for r in group),
                "test_overall_uar_mean": statistics.mean(float(r["test_overall_uar"]) for r in group),
                "test_overall_uar_sd": statistics.stdev(float(r["test_overall_uar"]) for r in group),
            })
    write_csv("aggregate_results.csv", aggregate)
    write_csv("validation_summary.csv", [{k: v for k, v in row.items() if k in {"architecture", "strategy", "strategy_name", "folds", "val_overall_uar_mean", "val_overall_uar_sd"}} for row in aggregate])
    write_csv("test_summary.csv", [{k: v for k, v in row.items() if k in {"architecture", "strategy", "strategy_name", "folds", "test_overall_uar_mean", "test_overall_uar_sd"}} for row in aggregate])

    paired = []
    for architecture in ("M1", "M2", "M3"):
        base = {r["fold"]: float(r["val_overall_uar"]) for r in runs if r["architecture"] == architecture and r["strategy"] == "S1"}
        for strategy in ("S2", "S3", "S4", "S5", "S6", "S7", "S8"):
            deltas = [float(r["val_overall_uar"]) - base[r["fold"]] for r in runs if r["architecture"] == architecture and r["strategy"] == strategy]
            paired.append({"architecture": architecture, "strategy": strategy, "strategy_name": STRATEGIES[strategy.lower()], "mean_val_delta_vs_equal": statistics.mean(deltas), "sd_val_delta_vs_equal": statistics.stdev(deltas), "folds_improved": sum(d > 0 for d in deltas), "folds_worsened": sum(d < 0 for d in deltas)})
    write_csv("paired_mtl_comparison.csv", paired)

    winners = []
    for architecture in ("M1", "M2", "M3"):
        candidates = [row for row in aggregate if row["architecture"] == architecture]
        winners.append(max(candidates, key=lambda row: float(row["val_overall_uar_mean"])))
    (OUT / "selected_winners.json").write_text(json.dumps(winners, indent=2) + "\n", encoding="utf-8")
    (OUT / "parameter_ownership.json").write_text(json.dumps({"M1": {"total": 29956, "shared": 26112, "depression": 1922, "parkinson": 1922}, "M2": {"total": 34244, "shared": 30400, "depression": 1922, "parkinson": 1922}, "M3": {"total": 29956, "shared": 26112, "depression": 1922, "parkinson": 1922}}, indent=2) + "\n", encoding="utf-8")
    write_csv("model_capacity.csv", [{"architecture": "M1", "model": ARCHITECTURES["m1"], "parameters": 29956}, {"architecture": "M2", "model": ARCHITECTURES["m2"], "parameters": 34244}, {"architecture": "M3", "model": ARCHITECTURES["m3"], "parameters": 29956}])
    write_csv("cohort_counts.csv", [{"architecture": r["architecture"], "strategy": r["strategy"], "fold": r["fold"], "train_samples": r.get("train_train_num_samples", ""), "val_care_samples": r.get("val_care_num_samples", ""), "val_wsm_samples": r.get("val_wsm_num_samples", "")} for r in runs])
    (OUT / "modality_contribution.json").write_text(json.dumps({"status": "not_run", "reason": "MTL001 protocol specifies strategy comparison; no post-hoc modality intervention was used for model selection."}, indent=2) + "\n", encoding="utf-8")
    (OUT / "residual_analysis.json").write_text(json.dumps({"status": "not_applicable", "note": "MTL001 compares multitask controllers; it is not a residual suppression experiment."}, indent=2) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text("# MTL001 Report\n\nMTL001 compares eight multitask strategies across three fixed multimodal architectures and five canonical joint CARE+WSM folds. All 120 runs completed and have automatic TEST evidence.\n\nValidation-only checkpoint selection is used; TEST is descriptive evidence.\n", encoding="utf-8")
    (OUT / "EXPERIMENT_PLAN.md").write_text("# MTL001 Experiment Plan\n\nThree architectures (M1 FeatureAnchoredM2, M2 TrimodalFeatureAnchoredM2, M3 VT012FeatureAnchoredM2) were evaluated with eight strategies (Equal, STCH, Progress, RA-STCH, GradNorm, PCGrad, CAGrad, DB-MTL) over five fixed joint CARE+WSM folds: 120 runs.\n", encoding="utf-8")
    winner_text = ", ".join(f"{w['architecture']}={w['strategy']} ({float(w['val_overall_uar_mean']):.4f})" for w in winners)
    (OUT / "FINAL_REPORT.md").write_text(f"# MTL001 Final Report\n\n## Outcome\n\nAll 120 planned runs completed. Each run has validation metrics, an Epoch-0 record, a selected checkpoint and automatic CARE/WSM TEST metrics.\n\n## Selection\n\nThe best validation strategy per architecture is: {winner_text}. Selection uses validation only; TEST was not used for choosing winners.\n\n## Evidence\n\nSee `all_results_by_fold.csv`, `aggregate_results.csv`, `validation_summary.csv`, `test_summary.csv` and `paired_mtl_comparison.csv`. The MTL strategy diagnostics are in `mtl_diagnostics.csv`.\n\n## Limitations\n\nThis report compares multitask controllers and does not claim modality attribution. Upstream supervised feature provenance remains subject to the project data audit.\n", encoding="utf-8")
    (OUT / "HANDOFF.md").write_text("# MTL001 Handoff\n\nMatrix status: 120/120 completed.\n\nPrimary report: `FINAL_REPORT.md`.\n\nCanonical result table: `all_results_by_fold.csv`.\n\nValidation is the selection source; TEST is descriptive evidence only.\n", encoding="utf-8")
    print(json.dumps({"runs": len(runs), "aggregate_rows": len(aggregate), "winners": winners}, indent=2))


if __name__ == "__main__":
    main()
