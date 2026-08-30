#!/usr/bin/env bash
# Train STAR-Net point forecast. Usage:
#   bash scripts/run_train.sh stk5s_20240510_d1 163 16 0
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GCNLSTM_ROOT="${GCNLSTM_ROOT:-$ROOT}"
export PYTHONPATH="${GCNLSTM_ROOT}:${GCNLSTM_ROOT}/experiment/tsipn_suite:${GCNLSTM_ROOT}/experiment/tsipn_suite/scripts:${PYTHONPATH:-}"

DS="${1:-stk5s_20240510_d1}"
NODES="${2:-163}"
BS="${3:-16}"
GPU="${4:-0}"
EPOCHS="${5:-800}"
SEED="${6:-0}"
MODEL="${7:-starnet}"
PY="${PYTHON:-python}"

mkdir -p "${GCNLSTM_ROOT}/experiment/tsipn_suite/logs" \
         "${GCNLSTM_ROOT}/experiment/tsipn_suite/results/runs"

echo "[$(date)] ${MODEL} ${DS} n=${NODES} bs=${BS} gpu=${GPU} epochs=${EPOCHS}"
exec "${PY}" "${GCNLSTM_ROOT}/experiment/tsipn_suite/scripts/train_multiseed.py" \
  --model "${MODEL}" --dataset "${DS}" --seed "${SEED}" --nodes "${NODES}" \
  --epochs "${EPOCHS}" --batch-size "${BS}" --gpu "${GPU}"
