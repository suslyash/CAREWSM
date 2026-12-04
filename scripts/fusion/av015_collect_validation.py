"""Collect saved AV-015 selected checkpoints and Validation summaries."""

from __future__ import annotations
import csv, hashlib, json, re, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs/fusion/av015"
OUT = ROOT / "reports/av015"
OUT.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    results = []
    for cp in sorted(
        LOG.glob(
            "g*__fold*_*/checkpoints/epoch=*_val_mean_corpora_tasks_macro_recall=*.pt"
        )
    ):
        m = re.match(r"(g[1-4])__fold(\d+)_", cp.parent.parent.name)
        epoch = int(re.search(r"epoch=(\d+)", cp.name).group(1))
        g, fold = m.group(1).upper(), int(m.group(2))
        config = ROOT / f"configs/fusion/av015/{g.lower()}__fold{fold}.yaml"
        summary = cp.parent.parent / "summary.txt"
        rows = list(csv.DictReader(summary.open(), delimiter=";"))
        row = next(r for r in rows if int(r["epoch"]) == epoch)
        results.append(
            {
                "configuration": g,
                "fold": fold,
                "epoch": epoch,
                "config": str(config.relative_to(ROOT)),
                "config_sha256": sha(config),
                "checkpoint": str(cp.relative_to(ROOT)),
                "checkpoint_sha256": sha(cp),
                "overall_val_uar": float(row["val_mean_corpora_tasks_macro_recall"]),
                "metrics": {k: row[k] for k in row if k.startswith("val_")},
            }
        )
    results.sort(key=lambda r: (r["configuration"], r["fold"]))
    (OUT / "validation_results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (OUT / "validation_results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "configuration",
                "fold",
                "epoch",
                "config",
                "config_sha256",
                "checkpoint",
                "checkpoint_sha256",
                "overall_val_uar",
            ]
        )
        [
            w.writerow(
                [
                    r[k]
                    for k in (
                        "configuration",
                        "fold",
                        "epoch",
                        "config",
                        "config_sha256",
                        "checkpoint",
                        "checkpoint_sha256",
                        "overall_val_uar",
                    )
                ]
            )
            for r in results
        ]
    with (OUT / "validation_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["configuration", "overall_val_uar_mean", "overall_val_uar_sd", "folds"]
        )
        for g in ("G1", "G2", "G3", "G4"):
            v = [r["overall_val_uar"] for r in results if r["configuration"] == g]
            w.writerow([g, statistics.mean(v), statistics.stdev(v), 5])
    print(
        json.dumps(
            {
                g: [
                    statistics.mean(
                        [
                            r["overall_val_uar"]
                            for r in results
                            if r["configuration"] == g
                        ]
                    ),
                    statistics.stdev(
                        [
                            r["overall_val_uar"]
                            for r in results
                            if r["configuration"] == g
                        ]
                    ),
                ]
                for g in ("G1", "G2", "G3", "G4")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
