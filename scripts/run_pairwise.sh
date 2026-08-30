#!/usr/bin/env bash
# Pairwise conjunction screening. Usage:
#   bash scripts/run_pairwise.sh [event] [gpu]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GCNLSTM_ROOT="${GCNLSTM_ROOT:-$ROOT}"
export PYTHONPATH="${GCNLSTM_ROOT}:${GCNLSTM_ROOT}/experiment/tsipn_suite:${GCNLSTM_ROOT}/experiment/tsipn_suite/scripts:${PYTHONPATH:-}"

EVENT="${1:-20240510_0512}"
GPU="${2:-0}"
PY="${PYTHON:-python}"

exec "${PY}" "${GCNLSTM_ROOT}/experiment/tsipn_suite/scripts/train_pairwise_pilot.py" \
  --event "${EVENT}" --gpu "${GPU}"
