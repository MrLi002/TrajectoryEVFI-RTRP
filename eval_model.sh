#!/usr/bin/env bash
set -euo pipefail
# DATASET=bsergb bash eval_model.sh checkpoint data_root [save_root] [extra args...]
ck="${1:?Pass checkpoint}"
root="${2:?Pass dataset root}"
dataset="${DATASET:-bsergb}"
out="${3:-eval/${dataset}/$(date +%Y%m%d_%H%M%S)}"
shift 2
if [[ $# -gt 0 ]]; then shift; fi
opts=()
if [[ "${SAVE_PRED:-1}" == 1 ]]; then opts+=(--save_pred); fi
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$dir/eval_model.py" --checkpoint "$ck" --dataset "$dataset" --data_root "$root" --save_root "$out" "${opts[@]}" "$@"
