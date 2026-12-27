#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

for config in configs/fusion/cross_corpus/cross_corpus_*_fold?.yaml; do
    scripts/run_experiment.sh "$config"
done
