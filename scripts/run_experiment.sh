#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]] || [[ $1 != train && $1 != eval ]]; then
    echo "Usage: $0 train CONFIG | eval CONFIG CHECKPOINT" >&2
    exit 2
fi

action=$1
config=$2
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f $config ]]; then
    config=$(realpath -- "$config")
else
    config=$(realpath -- "$root/$config")
fi

if [[ $action == eval ]]; then
    if [[ $# -ne 3 ]]; then
        echo "Evaluation requires a selected checkpoint file." >&2
        exit 2
    fi

    checkpoint=$(realpath -e -- "$3")
elif [[ $# -ne 2 ]]; then
    echo "Training takes one configuration path." >&2
    exit 2
fi

cd -- "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
python="$root/.venv/bin/python"
chimera="$root/.venv/bin/chimera-ml"

if [[ $action == train ]]; then
    # The SQLite client creates an empty default directory even when the experiment has its own artifact root.
    trap 'rmdir -- "$root/mlruns" 2>/dev/null || true' EXIT
    "$python" - "$config" <<'PY'
from pathlib import Path
import sys

import yaml
from mlflow import MlflowClient

config = yaml.safe_load(Path(sys.argv[1]).read_text())
name = config["experiment_info"]["params"]["experiment_name"]
logging = next(logger for logger in config["logging"] if logger["name"] == "mlflow_logger")
database = Path(logging["params"]["tracking_uri"].removeprefix("sqlite:///")).resolve()
artifacts = database.parent / "artifacts"
artifacts.mkdir(parents=True, exist_ok=True)
client = MlflowClient(tracking_uri=f"sqlite:///{database}")
if client.get_experiment_by_name(name) is None:
    client.create_experiment(name, artifact_location=(artifacts / name).as_uri())
PY
    "$chimera" train -c "$config"
    exit
fi

eval_config=$(mktemp --suffix=.yaml)
trap 'rm -f -- "$eval_config"' EXIT
"$python" - "$config" "$eval_config" <<'PY'
from pathlib import Path
import sys

import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
config["callbacks"] = [
    callback for callback in config["callbacks"]
    if callback["name"] == "carewsm_validation_monitor_callback"
]
Path(sys.argv[2]).write_text(yaml.safe_dump(config))
PY
"$chimera" eval -c "$eval_config" --checkpoint-path "$checkpoint"
