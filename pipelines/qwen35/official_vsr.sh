#!/usr/bin/env bash
set -euo pipefail

VSR_ROOT=/home/ZhangHuayu/Workspace/VSRTask
export DURATION=${DURATION:-10mins}
export PYTHON_BIN=${PYTHON_BIN:-/home/ZhangHuayu/miniconda3/envs/qwen35_vlm/bin/python}
export MODEL=${MODEL:-/data1/ZhangHuayu/models/Qwen3.5-9B}
export CHECKPOINT=${CHECKPOINT:-/data1/ZhangHuayu/checkpoints/vsr_patch_diff_qwen35_1_377_epoch10_4gpu/checkpoint-10.pt}
export THRESHOLD_CONFIG=${THRESHOLD_CONFIG:-$VSR_ROOT/configs/event_threshold_qwen35_t1000.json}
export QA_MEMORY_VIEW=${QA_MEMORY_VIEW:-structured_json}
export QA_EVENT_RETRIEVAL=${QA_EVENT_RETRIEVAL:-all}
export RUN_ROOT=${RUN_ROOT:-$VSR_ROOT/outputs/vsi_super_recall_stream_memory_v4_qwen35_${DURATION}}

exec "$VSR_ROOT/scripts/run_stream_event_memory_qwen35.sh" "${1:-all}"
