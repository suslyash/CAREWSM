#!/usr/bin/env bash
set -euo pipefail
for config in configs/fusion/at012_control/*.yaml; do
  echo "=== ${config} ==="
  .venv/bin/chimera-ml train -c "${config}"
done
