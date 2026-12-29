#!/usr/bin/env bash
# Turnkey multi-GPU MCCL launcher for mjlab + rsl_rl on Moore Threads MTT S5000.
#
# Supports 1, 2, 4, or 8 S5000 GPUs cleanly via --gpus (e.g. --gpus 2,3,4,5 or --gpus 0,1,2,3,4,5,6,7).
#
# Default isolation mode ("isolated"):
#   Each rank receives MUSA_VISIBLE_DEVICES=<phys_gpu_id> with LOCAL_RANK=0 and
#   distinct RANK=0..N-1. This matches full MCCL bandwidth (~48 GB/s on 4x S5000)
#   while preventing cross-GPU context leaks during rsl_rl broadcast_object_list.
#
# Shared mode ("shared"):
#   All ranks share MUSA_VISIBLE_DEVICES=<gpu_list> with LOCAL_RANK=0..N-1.
#
# Examples:
#   # Standard mjlab CLI multi-GPU training (2 GPUs):
#   ./launch_s5000_dist.sh --gpus 2,3 -- Mjlab-Cartpole-Balance \
#       --env.scene.num-envs 512 --agent.max-iterations 30 --agent.logger tensorboard
#
#   # Custom verification/benchmark script (4 GPUs):
#   ./launch_s5000_dist.sh --gpus 2,3,4,5 -- verify_dist_rl_s5000.py --mode g1-scale

set -euo pipefail

GPUS="${MUSA_VISIBLE_DEVICES:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-}"
PYTHON_BIN="${PYTHON:-python3}"
WARP_CACHE_DIR="${WARP_CACHE_PATH:-/tmp/s5000-warp-cache}"
MUSA_HOME_DIR="${MUSA_HOME:-/usr/local/musa}"
MODE="isolated"
BACKEND="warp"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage: launch_s5000_dist.sh [options] -- <mjlab-train-args | -m module ... | script.py ...>

Options:
  --gpus LIST          Comma-separated physical S5000 GPU IDs (e.g. 2,3,4,5 or 0,1,2,3,4,5,6,7)
  --backend NAME       Physics backend for default mjlab train args: warp (default) or ektro
  --master-addr ADDR   Rendezvous host (default: 127.0.0.1)
  --master-port PORT   Rendezvous port (default: auto-selected free local TCP port)
  --python PATH        Python executable (default: $PYTHON or python3)
  --warp-cache DIR     Shared Warp kernel cache path (default: $WARP_CACHE_PATH or /tmp/s5000-warp-cache)
  --mode MODE          GPU visibility mode: isolated (default) or shared
  -h, --help           Show this help message
EOF
}

require_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo "ERROR: Option '$1' requires a value." >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)
      require_arg "$1" "$#"
      GPUS="$2"
      shift 2
      ;;
    --backend)
      require_arg "$1" "$#"
      BACKEND="$2"
      shift 2
      ;;
    --master-addr)
      require_arg "$1" "$#"
      MASTER_ADDR="$2"
      shift 2
      ;;
    --master-port)
      require_arg "$1" "$#"
      MASTER_PORT="$2"
      shift 2
      ;;
    --python)
      require_arg "$1" "$#"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --warp-cache)
      require_arg "$1" "$#"
      WARP_CACHE_DIR="$2"
      shift 2
      ;;
    --mode)
      require_arg "$1" "$#"
      MODE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "ERROR: Missing command or mjlab task arguments after '--'." >&2
  usage >&2
  exit 2
fi

if [[ "${MODE}" != "isolated" && "${MODE}" != "shared" ]]; then
  echo "ERROR: --mode must be 'isolated' or 'shared', got '${MODE}'." >&2
  exit 2
fi

if [[ "${BACKEND}" != "warp" && "${BACKEND}" != "ektro" ]]; then
  echo "ERROR: --backend must be 'warp' or 'ektro', got '${BACKEND}'." >&2
  exit 2
fi

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
WORLD_SIZE="${#GPU_ARR[@]}"
if [[ "${WORLD_SIZE}" -lt 1 ]]; then
  echo "ERROR: --gpus must specify at least one GPU ID." >&2
  exit 2
fi
for g in "${GPU_ARR[@]}"; do
  if [[ -z "${g}" ]]; then
    echo "ERROR: Empty GPU ID in --gpus='${GPUS}'." >&2
    exit 2
  fi
done

if [[ -z "${MASTER_PORT}" ]]; then
  MASTER_PORT="$("${PYTHON_BIN}" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
fi

# Determine Python invocation:
#   - "-m <module> ..." -> run module directly
#   - "*.py ..."        -> run script directly
#   - otherwise         -> default to mjlab train (warp or ektro backend)
CMD_ARGS=()
if [[ "$1" == "-m" || "$1" == *.py ]]; then
  CMD_ARGS=("$@")
elif [[ "${BACKEND}" == "ektro" ]]; then
  CMD_ARGS=("-m" "sim_integration.ektro.train_mjlab_ektro" "$@")
else
  CMD_ARGS=("-m" "mjlab.scripts.train" "$@")
fi

mkdir -p "${WARP_CACHE_DIR}"

export MJLAB_USE_MUSA=1
export MUJOCO_GL=disable
export WARP_CACHE_PATH="${WARP_CACHE_DIR}"
export MUSA_HOME="${MUSA_HOME_DIR}"
export LD_LIBRARY_PATH="${MUSA_HOME_DIR}/lib:${LD_LIBRARY_PATH:-}"
if [[ "${BACKEND}" == "ektro" ]]; then
  export TVM_FFI_DISABLE_TORCH_C_DLPACK="${TVM_FFI_DISABLE_TORCH_C_DLPACK:-1}"
  export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi

if [[ "${WORLD_SIZE}" -eq 1 ]]; then
  echo "[launch_s5000_dist] Single-GPU launch: gpu=${GPU_ARR[0]} cmd=${PYTHON_BIN} ${CMD_ARGS[*]}"
  exec env \
    MUSA_VISIBLE_DEVICES="${GPU_ARR[0]}" \
    WORLD_SIZE=1 \
    RANK=0 \
    LOCAL_RANK=0 \
    "${PYTHON_BIN}" "${CMD_ARGS[@]}"
fi

echo "[launch_s5000_dist] Multi-GPU MCCL launch: world_size=${WORLD_SIZE} gpus=${GPUS} mode=${MODE} master=${MASTER_ADDR}:${MASTER_PORT}"

PIDS=()
cleanup() {
  local sig="$1"
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "-${sig}" "${pid}" 2>/dev/null || true
    fi
  done
}
terminate_and_reap() {
  cleanup TERM
  local deadline=$((SECONDS + 5))
  while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    local any_alive=0
    for pid in "${PIDS[@]:-}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        any_alive=1
        break
      fi
    done
    if [[ "${any_alive}" -eq 0 ]]; then
      break
    fi
    sleep 0.1
  done
  cleanup KILL
  for pid in "${PIDS[@]:-}"; do
    wait "${pid}" 2>/dev/null || true
  done
}
trap 'terminate_and_reap; exit 143' TERM
trap 'terminate_and_reap; exit 130' INT

for (( rank=0; rank<WORLD_SIZE; rank++ )); do
  if [[ "${MODE}" == "isolated" ]]; then
    RANK_VISIBLE="${GPU_ARR[${rank}]}"
    RANK_LOCAL=0
  else
    RANK_VISIBLE="${GPUS}"
    RANK_LOCAL="${rank}"
  fi

  env \
    MUSA_VISIBLE_DEVICES="${RANK_VISIBLE}" \
    MASTER_ADDR="${MASTER_ADDR}" \
    MASTER_PORT="${MASTER_PORT}" \
    WORLD_SIZE="${WORLD_SIZE}" \
    RANK="${rank}" \
    LOCAL_RANK="${RANK_LOCAL}" \
    "${PYTHON_BIN}" "${CMD_ARGS[@]}" &
  PIDS+=("$!")
done

FAIL=0
REMAINING="${WORLD_SIZE}"
while [[ "${REMAINING}" -gt 0 ]]; do
  rc=0
  wait -n -p DONE_PID || rc=$?
  REMAINING=$((REMAINING - 1))
  if [[ "${rc}" -ne 0 ]]; then
    echo "[launch_s5000_dist] ERROR: child pid ${DONE_PID:-unknown} exited with code ${rc}" >&2
    if [[ "${FAIL}" -eq 0 ]]; then
      FAIL="${rc}"
      terminate_and_reap
      break
    fi
  fi
done

exit "${FAIL}"
