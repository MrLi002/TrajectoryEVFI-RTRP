#!/usr/bin/env bash
set -euo pipefail
# bash train_model.sh <data_root> [save_dir] [extra pipeline args...]
root="${1:?Pass dataset root}"
dataset="${DATASET:-bsergb}"
out="${2:-train/${dataset}_rtrp}"
shift
if [[ $# -gt 0 ]]; then shift; fi
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$dir/pipeline.py" --dataset "$dataset" --data_root "$root" --save_dir "$out" \
    --endpoint_epochs "${ENDPOINT_EPOCHS:-40}" --motion_epochs "${MOTION_EPOCHS:-40}" \
    --synthesis_epochs "${SYN_EPOCHS:-40}" --joint_epochs "${JOINT_EPOCHS:-0}" \
    --motion_mode "${MOTION_MODE:-trajectory}" --num_worker "${WORKERS:-2}" "$@"
