#!/usr/bin/env bash
# Run the packaged H100 image with GPU.
# Default: print help. Pass a python script path after `--` or set CMD.
# Examples:
#   bash scripts/run_container.sh python experiment/tsipn_suite/scripts/train_multiseed.py --model starnet --dataset stk5s_20240510_d1 --nodes 163 --batch-size 16 --gpu 0
#   bash scripts/run_container.sh python experiment/tsipn_suite/scripts/train_pairwise_pilot.py --gpu 0
set -euo pipefail
IMAGE="${IMAGE:-starnet:h100-final}"
docker run --rm --gpus all \
  -e GCNLSTM_ROOT=/workspace \
  -e PYTHONPATH=/workspace:/workspace/experiment/tsipn_suite:/workspace/experiment/tsipn_suite/scripts \
  "${IMAGE}" "$@"
