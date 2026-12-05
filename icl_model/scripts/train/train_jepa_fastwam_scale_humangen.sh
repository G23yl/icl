#!/usr/bin/env bash
set -xuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NNODES="${NNODES:-2}"
export PREFLIGHT="${PREFLIGHT:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/workspace/tusifan/wm/guood/simple-icl/icl_model/runs/robotwin_jepa_fastwam_scale_use_quantile_norm}"

torchrun --nproc-per-node=1 \
    "${SCRIPT_DIR}/eval/run_bash_per_node.py" \
    "${SCRIPT_DIR}/eval/eval_jepa_fastwam_quantile_norm_prompt_empty_exchange.sh" \
    "${SCRIPT_DIR}/eval/eval_jepa_fastwam_quantile_norm_prompt_no_empty_exchange.sh"

bash "${SCRIPT_DIR}/train_zero1.sh" "${NPROC_PER_NODE}" task=jepa_fastwam_scale_humangen "$@"

torchrun --nproc-per-node=1 \
    "${SCRIPT_DIR}/eval/run_bash_per_node.py" \
    "${SCRIPT_DIR}/eval/eval_jepa_fastwam_scale_quantile_norm_prompt_empty.sh" \
    "${SCRIPT_DIR}/eval/eval_jepa_fastwam_scale_quantile_norm_prompt_no_empty.sh"
