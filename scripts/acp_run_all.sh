#!/usr/bin/env bash
# ==========================================================================
# ACP platform launch — full experiment sweep on dual H100 80G
# ==========================================================================
#   bash scripts/acp_run_all.sh
#
# Pipeline: Stage-1 point forecast → Stage-2 uncertainty (NLL) → summary
# Models:   STAR-Net (GATLSTM) + GCNLSTM + LSTM + GWN
# Graph ablation (STAR-Net only): eu / identity / prior
# Datasets: 7 × STK HPOP 5s d1 storms + SGP4 510
#
# GPU assignment:
#   GPU 0 — STAR-Net (slow; per-step GAT + gradient checkpoint)
#   GPU 1 — GCNLSTM / LSTM / GWN (fast; one shot each)
#
# Results: /workspace/experiment/tsipn_suite/results/runs/<exp_id>/
#          (mount a host volume via -v if you need persistence)
# ==========================================================================
set -euo pipefail
ROOT="${GCNLSTM_ROOT:-/workspace}"
if [[ -x /opt/conda/bin/python ]]; then
  export PATH="/opt/conda/bin:${PATH:-/usr/bin}"
  export PYTHON="${PYTHON:-/opt/conda/bin/python}"
fi
export GCNLSTM_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}:${ROOT}/experiment/tsipn_suite:${ROOT}/experiment/tsipn_suite/scripts"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"
HEARTBEAT_SEC="${HEARTBEAT_SEC:-10}"

EPOCHS="${EPOCHS:-800}"
UNC_EPOCHS="${UNC_EPOCHS:-301}"
BS="${BS:-16}"           # STAR-Net 80GB safe
BS_FAST="${BS_FAST:-32}" # LSTM/GWN/GCNLSTM can use larger batch
SEED="${SEED:-0}"

# dataset → node count
declare -A NODES
NODES[stk5s_20240510_d1]=163
NODES[stk5s_20240511_d1]=163
NODES[stk5s_20240512_d1]=163
NODES[stk5s_20230420_d1]=163
NODES[stk5s_20231102_d1]=163
NODES[stk5s_20241007_d1]=161
NODES[stk5s_20250529_d1]=153
NODES[510]=162

DATASETS_MAIN="stk5s_20240510_d1 stk5s_20231102_d1 stk5s_20241007_d1"
DATASETS_ALL="${DATASETS_MAIN} stk5s_20240511_d1 stk5s_20240512_d1 stk5s_20230420_d1 stk5s_20250529_d1 510"

LOGDIR="${ROOT}/experiment/tsipn_suite/logs/acp"
mkdir -p "${LOGDIR}"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

train_stage1() {
    local model=$1 ds=$2 gpu=$3 bs=$4 graph=${5:-eu}
    local n=${NODES[$ds]}
    local tag="${model}_${ds}_n${n}_seed${SEED}_strict"
    [[ "$graph" != "eu" ]] && tag="${tag}_g${graph}"
    local logf="${LOGDIR}/${tag}.log"

    echo "[$(ts)] START stage-1 ${tag} gpu=${gpu}" | tee -a "${LOGDIR}/queue.log"
    ${PY} ${ROOT}/experiment/tsipn_suite/scripts/train_multiseed.py \
        --model "${model}" --dataset "${ds}" --seed "${SEED}" \
        --nodes "${n}" --epochs "${EPOCHS}" --batch-size "${bs}" \
        --gpu "${gpu}" --graph "${graph}" \
        2>&1 | tee "${logf}"
    echo "[$(ts)] DONE  stage-1 ${tag}" | tee -a "${LOGDIR}/queue.log"
}

train_stage2() {
    local ds=$1 gpu=$2 stage1_dir=$3 graph=${4:-eu}
    local n=${NODES[$ds]}
    echo "[$(ts)] START stage-2 unc ${ds} gpu=${gpu}" | tee -a "${LOGDIR}/queue.log"
    ${PY} ${ROOT}/experiment/tsipn_suite/scripts/train_uncertainty.py \
        --stage1-dir "${stage1_dir}" --dataset "${ds}" --nodes "${n}" \
        --batch-size "${BS}" --gpu "${gpu}" --epochs "${UNC_EPOCHS}" \
        --graph "${graph}" \
        2>&1 | tee "${LOGDIR}/unc_${ds}_seed${SEED}.log"
    echo "[$(ts)] DONE  stage-2 unc ${ds}" | tee -a "${LOGDIR}/queue.log"
}

# ------------------------------------------------------------------
# GPU 0: STAR-Net (all datasets, 3 graph modes for the main 3)
# ------------------------------------------------------------------
gpu0_queue() {
    # Primary datasets × graph ablation
    for ds in ${DATASETS_MAIN}; do
        for graph in eu identity prior; do
            train_stage1 starnet "${ds}" 0 "${BS}" "${graph}"
            # stage-2 only for eu (default) — can uncomment for all
            if [[ "$graph" == "eu" ]]; then
                local n=${NODES[$ds]}
                local s1="experiment/tsipn_suite/results/runs/starnet_${ds}_n${n}_seed${SEED}_strict"
                train_stage2 "${ds}" 0 "${s1}" eu
            fi
        done
    done
    # Remaining datasets, eu only
    for ds in stk5s_20240511_d1 stk5s_20240512_d1 stk5s_20230420_d1 stk5s_20250529_d1 510; do
        train_stage1 starnet "${ds}" 0 "${BS}" eu
        local n=${NODES[$ds]}
        local s1="experiment/tsipn_suite/results/runs/starnet_${ds}_n${n}_seed${SEED}_strict"
        train_stage2 "${ds}" 0 "${s1}" eu
    done
}

# ------------------------------------------------------------------
# GPU 1: GCNLSTM, LSTM, GWN (all datasets)
# ------------------------------------------------------------------
gpu1_queue() {
    for model in gcnlstm lstm gwn; do
        for ds in ${DATASETS_ALL}; do
            train_stage1 "${model}" "${ds}" 1 "${BS_FAST}" eu
        done
    done
    # GCNLSTM graph ablation on main datasets
    for ds in ${DATASETS_MAIN}; do
        for graph in identity prior; do
            train_stage1 gcnlstm "${ds}" 1 "${BS_FAST}" "${graph}"
        done
    done
}

# ------------------------------------------------------------------
# Launch both GPUs in parallel. ACP treats a silent foreground `wait`
# as job completion, so keep printing heartbeats + log tails.
# ------------------------------------------------------------------
foreground_watch() {
    local -a pids=("$@")
    echo "[$(ts)] watching pids: ${pids[*]} heartbeat=${HEARTBEAT_SEC}s" | tee -a "${LOGDIR}/queue.log"
    while :; do
        local alive=0 line="" pid
        for pid in "${pids[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                alive=1
                line+=" ${pid}=run"
            else
                line+=" ${pid}=done"
            fi
        done
        echo "[$(ts)] heartbeat${line}" | tee -a "${LOGDIR}/queue.log"
        local f
        for f in "${LOGDIR}/gpu0.out" "${LOGDIR}/gpu1.out"; do
            if [[ -s "$f" ]]; then
                echo "----- $(basename "$f") -----"
                tail -n 4 "$f" || true
            fi
        done
        [[ "${alive}" -eq 0 ]] && break
        sleep "${HEARTBEAT_SEC}"
    done
    local rc=0 pid
    for pid in "${pids[@]}"; do
        if wait "${pid}"; then
            echo "[$(ts)] pid ${pid} ok" | tee -a "${LOGDIR}/queue.log"
        else
            echo "[$(ts)] pid ${pid} FAILED ($?)" | tee -a "${LOGDIR}/queue.log"
            rc=1
        fi
    done
    return "${rc}"
}

echo "========================================"
echo " ACP sweep — $(ts)"
echo " EPOCHS=${EPOCHS} UNC_EPOCHS=${UNC_EPOCHS} BS=${BS}/${BS_FAST} SEED=${SEED}"
echo " Datasets: ${DATASETS_ALL}"
echo "========================================"

gpu0_queue >"${LOGDIR}/gpu0.out" 2>&1 &
PID0=$!
gpu1_queue >"${LOGDIR}/gpu1.out" 2>&1 &
PID1=$!
foreground_watch "${PID0}" "${PID1}"
echo "[$(ts)] GPU0/GPU1 finished" | tee -a "${LOGDIR}/queue.log"
echo "[$(ts)] ALL DONE" | tee -a "${LOGDIR}/queue.log"
