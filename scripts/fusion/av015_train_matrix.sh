#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
for config in configs/fusion/av015/g{1,2,3,4}__fold{0,1,2,3,4}.yaml; do
  echo "[av015] START ${config}"
  .venv/bin/chimera-ml train -c "$config"
  echo "[av015] DONE ${config}"
done
