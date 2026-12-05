#!/usr/bin/env bash
set -xuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NNODES="${NNODES:-2}"
export PREFLIGHT="${PREFLIGHT:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export OUTPUT_DIR="/mnt/workspace/tusifan/wm/guood/simple-icl/icl_model/runs/gpu_burn"

bash "${SCRIPT_DIR}/train_zero1.sh" "${NPROC_PER_NODE}" task=skeleicl_humangen \
    batch_size=1 num_epochs=15 save_every=0 "$@"

sleep 3600