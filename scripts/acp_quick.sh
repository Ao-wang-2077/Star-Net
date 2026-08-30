#!/usr/bin/env bash
# ==========================================================================
# ACP quick run — 3 main storms only, eu graph, both stages
# ==========================================================================
#   bash scripts/acp_quick.sh
#
# ~6–8 h on dual H100 80G (STAR-Net ~2 h/dataset × 3 on GPU0,
# rest finishes faster on GPU1).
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
BS=16
SEED=0
LOGDIR="${ROOT}/experiment/tsipn_suite/logs/acp"
mkdir -p "${LOGDIR}"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

run1() {
    local model=$1 ds=$2 gpu=$3 bs=$4 n=$5
    echo "[$(ts)] ${model} ${ds} gpu=${gpu}" | tee -a "${LOGDIR}/queue.log"
    ${PY} ${ROOT}/experiment/tsipn_suite/scripts/train_multiseed.py \
        --model "${model}" --dataset "${ds}" --seed ${SEED} \
        --nodes "${n}" --epochs "${EPOCHS}" --batch-size "${bs}" --gpu "${gpu}" \
        2>&1 | tee "${LOGDIR}/${model}_${ds}.log"
}

unc() {
    local ds=$1 gpu=$2 s1=$3 n=$4
    ${PY} ${ROOT}/experiment/tsipn_suite/scripts/train_uncertainty.py \
        --stage1-dir "${s1}" --dataset "${ds}" --nodes "${n}" \
        --batch-size ${BS} --gpu "${gpu}" --epochs 301 \
        2>&1 | tee "${LOGDIR}/unc_${ds}.log"
}

gpu0() {
    for ds in stk5s_20240510_d1 stk5s_20231102_d1 stk5s_20241007_d1; do
        local n=163; [[ "$ds" == *1007* ]] && n=161
        run1 starnet "$ds" 0 ${BS} "$n"
        unc "$ds" 0 "experiment/tsipn_suite/results/runs/starnet_${ds}_n${n}_seed0_strict" "$n"
    done
}

gpu1() {
    for model in gcnlstm lstm gwn; do
        for ds in stk5s_20240510_d1 stk5s_20231102_d1 stk5s_20241007_d1; do
            local n=163; [[ "$ds" == *1007* ]] && n=161
            run1 "$model" "$ds" 1 32 "$n"
        done
    done
}

# Dual-GPU workers write to files. ACP kills jobs if the *foreground*
# process goes silent, so the parent must keep printing until both exit.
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

echo "[$(ts)] === ACP quick start ===" | tee -a "${LOGDIR}/queue.log"
gpu0 >"${LOGDIR}/gpu0.out" 2>&1 &
PID0=$!
gpu1 >"${LOGDIR}/gpu1.out" 2>&1 &
PID1=$!
foreground_watch "${PID0}" "${PID1}"
echo "[$(ts)] === ACP quick done ===" | tee -a "${LOGDIR}/queue.log"
