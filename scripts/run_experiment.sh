#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 CONFIG" >&2
    exit 2
fi

config=$1
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if [[ -f $config ]]; then
    config=$(realpath -- "$config")
else
    config=$(realpath -e -- "$root/$config")
fi

cd -- "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"

"$root/.venv/bin/chimera-ml" train -c "$config"