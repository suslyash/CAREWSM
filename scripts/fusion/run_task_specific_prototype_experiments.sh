#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"

shopt -s nullglob
configs=(configs/fusion/task_specific_prototypes/*_fold*.yaml)
if (( ${#configs[@]} == 0 )); then
    printf 'No task-specific prototype experiment configurations found.\n' >&2
    exit 1
fi

for config in "${configs[@]}"; do
    run=${config##*/}
    run=${run%.yaml}
    printf 'Running %s, fold %s\n' "${run%_fold*}" "${run##*_fold}"
    bash "$root/scripts/run_experiment.sh" "$config"
done
