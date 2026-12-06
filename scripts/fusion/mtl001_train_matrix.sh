#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNS="$ROOT/logs/fusion/mtl001"
mkdir -p "$RUNS"

for config in "$ROOT"/configs/fusion/mtl001/*.yaml; do
  echo "=== $config ==="
  "$ROOT/.venv/bin/chimera-ml" train -c "$config"
  run_name="$(basename "$config" .yaml)"
  run_directory="$(find "$RUNS" -mindepth 1 -maxdepth 1 -type d -name "${run_name}_*" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  test -n "$run_directory"
  "$ROOT/.venv/bin/python" "$ROOT/scripts/fusion/mtl001_eval_one.py" \
    --config "$config" \
    --run-directory "$run_directory"
done
