#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNS="$ROOT/logs/fusion/mtl001"
mkdir -p "$RUNS"

for config in "$ROOT"/configs/fusion/mtl001/*.yaml; do
  run_name="$(basename "$config" .yaml)"
  completed_directory=""
  while IFS= read -r candidate; do
    if test -f "$candidate/test_result.json"; then
      completed_directory="$candidate"
      break
    fi
  done < <(find "$RUNS" -mindepth 1 -maxdepth 1 -type d -name "${run_name}_*" -print)
  if test -n "$completed_directory"; then
    echo "[skip completed] $run_name -> $completed_directory"
    continue
  fi

  echo "=== $config ==="
  "$ROOT/.venv/bin/chimera-ml" train -c "$config"
  run_directory="$(find "$RUNS" -mindepth 1 -maxdepth 1 -type d -name "${run_name}_*" -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  test -n "$run_directory"
  "$ROOT/.venv/bin/python" "$ROOT/scripts/fusion/mtl001_eval_one.py" \
    --config "$config" \
    --run-directory "$run_directory"
done
