#!/usr/bin/env bash
set -euo pipefail

VSR_ROOT=/home/ZhangHuayu/Workspace/VSRTask
exec "$VSR_ROOT/pipelines/qwen35/patchdiff.sh" "$@"
