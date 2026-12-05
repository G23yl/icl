#!/usr/bin/env bash
set -xuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NNODES="${NNODES:-2}"
export PREFLIGHT="${PREFLIGHT:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export OUTPUT_DIR="/mnt/workspace/tusifan/wm/guood/simple-icl/icl_model/runs/robotwin_skeleicl_use_quantile_norm"

bash "${SCRIPT_DIR}/train_zero1.sh" "${NPROC_PER_NODE}" task=skeleicl_humangen "$@"

torchrun --nproc-per-node=1 "${SCRIPT_DIR}/eval/run_bash_per_node.py" "${SCRIPT_DIR}/eval/eval_skeleicl_quantile_norm_prompt_empty.sh" "${SCRIPT_DIR}/eval/eval_skeleicl_quantile_norm_prompt_no_empty.sh"