#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
config=$(realpath -e -- "$1")
checkpoint=$(realpath -e -- "$2")
shift 2
cd -- "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python scripts/audio/extract_audio_features.py "$config" "$checkpoint" "$@"
