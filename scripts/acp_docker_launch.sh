#!/usr/bin/env bash
# ==========================================================================
# ACP 平台 Docker 启动命令
# ==========================================================================
# 构建镜像（在平台上）:
#   bash scripts/build_and_save_image.sh
#
# 全量实验（~2–3 天，双 H100 80G）:
#   docker run --rm --gpus all \
#     -v $(pwd)/output:/workspace/experiment/tsipn_suite/results \
#     starnet:h100-final \
#     bash scripts/acp_run_all.sh
#
# 快速跑 3 个主场景（~6–8 h）:
#   docker run --rm --gpus all \
#     -v $(pwd)/output:/workspace/experiment/tsipn_suite/results \
#     starnet:h100-final \
#     bash scripts/acp_quick.sh
#
# 单条命令:
#   docker run --rm --gpus all starnet:h100-final \
#     python experiment/tsipn_suite/scripts/train_multiseed.py \
#     --model starnet --dataset stk5s_20240510_d1 --nodes 163 \
#     --batch-size 16 --gpu 0 --epochs 800
# ==========================================================================

IMAGE="${IMAGE:-starnet:h100-final}"
SCRIPT="${1:-scripts/acp_run_all.sh}"

docker run --rm --gpus all \
  -e GCNLSTM_ROOT=/workspace \
  -e PYTHONPATH=/workspace:/workspace/experiment/tsipn_suite:/workspace/experiment/tsipn_suite/scripts \
  -v "$(pwd)/output:/workspace/experiment/tsipn_suite/results" \
  "${IMAGE}" \
  bash "${SCRIPT}"
