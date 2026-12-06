#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
for config in "$ROOT"/configs/fusion/vt012/*.yaml; do
  echo "=== $config ==="
  "$ROOT/.venv/bin/chimera-ml" train -c "$config"
done
