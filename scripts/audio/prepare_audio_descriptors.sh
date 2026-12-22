#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
for extractor in extract_egemaps extract_disvoice extract_wav2vec extract_trillsson extract_audeering_emotionmsp; do
    "$root/.venv/bin/python" "$root/care_scripts/audio_descriptors/$extractor.py" "$@"
done
