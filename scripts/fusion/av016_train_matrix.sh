#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

for config in configs/fusion/av016/{h1,h2,h3}__fold{0,1,2,3,4}.yaml; do
  if [[ "$config" == "configs/fusion/av016/h1__fold0.yaml" ]]; then
    continue
  fi
  echo "[av016] START ${config}"
  .venv/bin/chimera-ml train -c "$config"
  echo "[av016] DONE ${config}"
done
