"""Launch the five AV-012 stored-audio-logit folds through Chimera-ML."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/fusion/av012_feature_anchor"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    args = parser.parse_args()
    for fold in args.folds:
        if fold not in range(5):
            raise ValueError("fold must be 0, 1, 2, 3 or 4")
        config = CONFIGS / f"av__m2__l1__fold{fold}.yaml"
        subprocess.run(
            [str(ROOT / ".venv/bin/chimera-ml"), "train", "-c", str(config)],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()
