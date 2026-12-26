#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

for mode in shared shared_task shared_corpus shared_corpus_task cross_task shared_calibration shared_corpus_task_cross; do
    experiment="llm_a2_g2_v4_${mode}_prototype_residual"
    for fold in 0 1 2 3 4; do
        config="configs/fusion/shared_prototype_residual/${experiment}_fold${fold}.yaml"
        printf 'Running %s, fold %s\n' "$experiment" "$fold"
        bash "$root/scripts/run_experiment.sh" "$config"
    done
done
