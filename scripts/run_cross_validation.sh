#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
prefix=$1
for fold in 0 1 2 3 4; do
    "$root/scripts/run_experiment.sh" train "${prefix}_fold${fold}.yaml"
done
