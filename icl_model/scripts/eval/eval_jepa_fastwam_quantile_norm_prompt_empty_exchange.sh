#!/usr/bin/env bash
set -xuo pipefail

cd /mnt/workspace/tusifan/wm/guood/simple-icl/RoboTwin

SKELEICL_EXCHANGED_DEMO=1 \
SKELEICL_EMPTY_PROMPT=1 \
SKELEICL_UPSTREAM_MODEL_TASK_CONFIG=jepa_fastwam_humangen \
SKELEICL_CHECKPOINT_PATH=/mnt/workspace/tusifan/wm/guood/simple-icl/icl_model/runs/robotwin_jepa_fastwam_use_quantile_norm/checkpoints/weights/step_017910.pt \
SKELEICL_DATASET_STATS_PATH=/mnt/workspace/tusifan/wm/guood/simple-icl/data/robotwin_data/meta/action_stats.json \
EVAL_OUTPUT_DIR=/mnt/workspace/tusifan/wm/guood/simple-icl/RoboTwin/eval_jepa_fastwam_quantile_norm_prompt_empty_exchange \
bash scripts/eval_policy.sh multitask \
  --config env_cfg/eval/zeroshot_tasks_8gpus.yml \
  --policy-name SkeleICL \
  --ckpt-name suibian \
  --env-cfg-type franka \
  --policy-conda-env suibian \
  --eval-env-conda-env suibian \
  --action-type ee
