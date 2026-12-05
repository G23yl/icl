#!/usr/bin/env bash
set -xuo pipefail

cd /mnt/workspace/tusifan/wm/guood/simple-icl/RoboTwin

SKELEICL_EMPTY_PROMPT=1 \
SKELEICL_UPSTREAM_MODEL_TASK_CONFIG=fastwam_humangen \
SKELEICL_CHECKPOINT_PATH=/mnt/workspace/tusifan/wm/guood/simple-icl/icl_model/runs/robotwin_fastwam/checkpoints/weights/step_017910.pt \
SKELEICL_DATASET_STATS_PATH=/mnt/workspace/tusifan/wm/guood/simple-icl/data/robotwin_data/meta/action_stats_no_fixed.json \
EVAL_OUTPUT_DIR=/mnt/workspace/tusifan/wm/guood/simple-icl/RoboTwin/eval_fastwam_zscore_norm_prompt_empty \
bash scripts/eval_policy.sh multitask \
  --config env_cfg/eval/zeroshot_tasks_8gpus.yml \
  --policy-name SkeleICL1 \
  --ckpt-name suibian \
  --env-cfg-type franka \
  --policy-conda-env suibian \
  --eval-env-conda-env suibian \
  --action-type ee