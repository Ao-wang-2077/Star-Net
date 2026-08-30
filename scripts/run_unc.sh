#!/usr/bin/env bash
# Stage-2 uncertainty (GATLSTMunc + NLL). Usage:
#   bash scripts/run_unc.sh <stage1_run_dir> [dataset] [nodes] [bs] [gpu]
# Example:
#   bash scripts/run_unc.sh experiment/tsipn_suite/results/runs/starnet_stk5s_20240510_d1_n163_seed0_strict
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GCNLSTM_ROOT="${GCNLSTM_ROOT:-$ROOT}"
export PYTHONPATH="${GCNLSTM_ROOT}:${GCNLSTM_ROOT}/experiment/tsipn_suite:${GCNLSTM_ROOT}/experiment/tsipn_suite/scripts:${PYTHONPATH:-}"

STAGE1="${1:?stage-1 run directory with model.pth}"
DS="${2:-stk5s_20240510_d1}"
NODES="${3:-163}"
BS="${4:-16}"
GPU="${5:-0}"
EPOCHS="${6:-301}"
PY="${PYTHON:-python}"

exec "${PY}" "${GCNLSTM_ROOT}/experiment/tsipn_suite/scripts/train_uncertainty.py" \
  --stage1-dir "${STAGE1}" --dataset "${DS}" --nodes "${NODES}" \
  --batch-size "${BS}" --gpu "${GPU}" --epochs "${EPOCHS}"
