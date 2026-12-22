"""Compare historical and current audio features and validation metrics."""

import pickle
from pathlib import Path

import numpy as np

from common.carewsm_split_metadata import canonical_samples


ROOTS = {
    "CARE": Path("/media/maxim/Databases/CARE"),
    "WSM": Path("/media/maxim/Databases/WSM_NEW"),
}

MODELS = (
    ("audio_id1", "audio_id11"),
    ("audio_id2", "audio_id21"),
    ("audio_id4", "audio_id41"),
)

FIELDS = (
    "shared_features",
    "depression_features",
    "pd_features",
    "logits",
    "probs",
)

TASKS = ("depression", "parkinson")

ATOL = 1e-5
RTOL = 1e-4


def macro_recall(
    targets: list[float],
    predictions: list[bool],
) -> float:
    """Calculate unweighted average recall for binary classification."""
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    recalls = []

    for label in (0, 1):
        mask = targets == label

        if not mask.any():
            return float("nan")

        recalls.append(
            float((predictions[mask] == label).mean())
        )

    return float(np.mean(recalls))


def main() -> None:
    """Compare audio artifacts and explain validation metric differences."""
    for old_name, new_name in MODELS:
        print(f"\n{'=' * 80}")
        print(f"{old_name} -> {new_name}")
        print("=" * 80)

        fold_results = []

        for fold in range(5):
            print(f"\nFOLD {fold}")

            statistics = {
                field: {
                    "exact": 0,
                    "close": 0,
                    "invalid": 0,
                    "max_error": 0.0,
                    "sum_error": 0.0,
                    "elements": 0,
                }
                for field in FIELDS
            }

            counts = {
                "matched": 0,
                "old_only": 0,
                "new_only": 0,
                "neither": 0,
            }

            changed_predictions = np.zeros(2, dtype=np.int64)
            fold_scores = []

            for corpus, root in ROOTS.items():
                validation = {
                    task: {
                        "old_all": ([], []),
                        "old_common": ([], []),
                        "new_common": ([], []),
                        "new_all": ([], []),
                    }
                    for task in TASKS
                }

                for population, record in canonical_samples(
                    root, corpus, fold
                ):
                    profile = record["profile_id"].removeprefix(
                        "PROFILE_"
                    )
                    video = record["video_id"].removeprefix(
                        "VIDEO_"
                    )

                    directory = (
                        root
                        / "extracted_unimodal"
                        / record["label_id"]
                        / record["subgroup"]
                        / f"PROFILE_{profile}"
                        / f"VIDEO_{video}"
                    )

                    old_path = (
                        directory / f"{old_name}_fold{fold}.pickle"
                    )
                    new_path = (
                        directory / f"{new_name}_fold{fold}.pickle"
                    )

                    old = None
                    new = None

                    if old_path.is_file():
                        with old_path.open("rb") as handle:
                            old = pickle.load(handle)

                    if new_path.is_file():
                        with new_path.open("rb") as handle:
                            new = pickle.load(handle)

                    if old is None and new is None:
                        counts["neither"] += 1
                        continue

                    if old is None:
                        counts["new_only"] += 1
                    elif new is None:
                        counts["old_only"] += 1
                    else:
                        counts["matched"] += 1

                        for field in FIELDS:
                            stats = statistics[field]

                            if field not in old or field not in new:
                                stats["invalid"] += 1
                                continue

                            a = np.asarray(
                                old[field], dtype=np.float64
                            )
                            b = np.asarray(
                                new[field], dtype=np.float64
                            )

                            if (
                                a.shape != b.shape
                                or a.size == 0
                                or not np.isfinite(a).all()
                                or not np.isfinite(b).all()
                            ):
                                stats["invalid"] += 1
                                continue

                            error = np.abs(a - b)

                            stats["exact"] += int(
                                np.array_equal(a, b)
                            )
                            stats["close"] += int(
                                np.allclose(
                                    a,
                                    b,
                                    atol=ATOL,
                                    rtol=RTOL,
                                )
                            )
                            stats["max_error"] = max(
                                stats["max_error"],
                                float(error.max()),
                            )
                            stats["sum_error"] += float(error.sum())
                            stats["elements"] += error.size

                    old_predictions = None
                    new_predictions = None

                    if old is not None:
                        logits = np.asarray(old["logits"])

                        if (
                            logits.shape != (2,)
                            or not np.isfinite(logits).all()
                        ):
                            raise ValueError(
                                f"Invalid logits: {old_path}"
                            )

                        old_predictions = logits > 0

                    if new is not None:
                        logits = np.asarray(new["logits"])

                        if (
                            logits.shape != (2,)
                            or not np.isfinite(logits).all()
                        ):
                            raise ValueError(
                                f"Invalid logits: {new_path}"
                            )

                        new_predictions = logits > 0

                    if (
                        old_predictions is not None
                        and new_predictions is not None
                    ):
                        changed_predictions += (
                            old_predictions != new_predictions
                        )

                    if population != f"val_{corpus.lower()}":
                        continue

                    for index, task in enumerate(TASKS):
                        target = record["targets"][task]

                        if target is None:
                            continue

                        groups = validation[task]

                        if old_predictions is not None:
                            targets, predictions = groups["old_all"]
                            targets.append(target)
                            predictions.append(old_predictions[index])

                        if new_predictions is not None:
                            targets, predictions = groups["new_all"]
                            targets.append(target)
                            predictions.append(new_predictions[index])

                        if (
                            old_predictions is not None
                            and new_predictions is not None
                        ):
                            targets, predictions = groups["old_common"]
                            targets.append(target)
                            predictions.append(old_predictions[index])

                            targets, predictions = groups["new_common"]
                            targets.append(target)
                            predictions.append(new_predictions[index])

                print(f"\n{corpus} validation:")

                for task in TASKS:
                    groups = validation[task]

                    scores = {
                        name: macro_recall(targets, predictions)
                        for name, (targets, predictions) in groups.items()
                    }

                    fold_scores.append(scores)

                    implementation_delta = (
                        scores["new_common"] - scores["old_common"]
                    )
                    population_delta = (
                        scores["new_all"] - scores["new_common"]
                    )

                    print(f"  {task}:")
                    print(
                        f"    Old samples: "
                        f"{len(groups['old_all'][0])}"
                    )
                    print(
                        f"    New samples: "
                        f"{len(groups['new_all'][0])}"
                    )
                    print(
                        f"    Common samples: "
                        f"{len(groups['old_common'][0])}"
                    )
                    print(
                        f"    Old all UAR:    "
                        f"{scores['old_all']:.6f}"
                    )
                    print(
                        f"    Old common UAR: "
                        f"{scores['old_common']:.6f}"
                    )
                    print(
                        f"    New common UAR: "
                        f"{scores['new_common']:.6f}"
                    )
                    print(
                        f"    New all UAR:    "
                        f"{scores['new_all']:.6f}"
                    )
                    print(
                        f"    Implementation delta: "
                        f"{implementation_delta * 100:+.4f} pp"
                    )
                    print(
                        f"    Population delta:     "
                        f"{population_delta * 100:+.4f} pp"
                    )

            print("\nArtifact counts:")

            for name, count in counts.items():
                print(f"  {name}: {count}")

            print("\nFeature comparison:")

            for field, stats in statistics.items():
                mae = (
                    stats["sum_error"] / stats["elements"]
                    if stats["elements"]
                    else float("nan")
                )

                print(
                    f"  {field}: "
                    f"exact={stats['exact']}/{counts['matched']}, "
                    f"close={stats['close']}/{counts['matched']}, "
                    f"invalid={stats['invalid']}, "
                    f"MAE={mae:.8e}, "
                    f"max_error={stats['max_error']:.8e}"
                )

            print("\nChanged predictions:")

            for index, task in enumerate(TASKS):
                print(
                    f"  {task}: "
                    f"{changed_predictions[index]}/{counts['matched']}"
                )

            mean_scores = {
                name: float(
                    np.mean([scores[name] for scores in fold_scores])
                )
                for name in (
                    "old_all",
                    "old_common",
                    "new_common",
                    "new_all",
                )
            }

            fold_results.append(mean_scores)

            print("\nOverall validation UAR:")

            for name, score in mean_scores.items():
                print(f"  {name}: {score:.6f}")

            old_population_delta = (
                mean_scores["old_common"] - mean_scores["old_all"]
            )
            implementation_delta = (
                mean_scores["new_common"] - mean_scores["old_common"]
            )
            new_population_delta = (
                mean_scores["new_all"] - mean_scores["new_common"]
            )
            total_delta = (
                mean_scores["new_all"] - mean_scores["old_all"]
            )

            print(
                f"  Old population delta: "
                f"{old_population_delta * 100:+.4f} pp"
            )
            print(
                f"  Implementation delta: "
                f"{implementation_delta * 100:+.4f} pp"
            )
            print(
                f"  New population delta: "
                f"{new_population_delta * 100:+.4f} pp"
            )
            print(
                f"  Total delta:          "
                f"{total_delta * 100:+.4f} pp"
            )

        print("\nMean validation UAR across five folds:")

        for name in (
            "old_all",
            "old_common",
            "new_common",
            "new_all",
        ):
            value = np.mean(
                [scores[name] for scores in fold_results]
            )
            print(f"  {name}: {value:.6f}")


if __name__ == "__main__":
    main()