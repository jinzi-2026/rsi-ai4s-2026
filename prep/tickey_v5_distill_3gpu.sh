#!/usr/bin/env bash
# ==============================================================================
# rsi-ai4s-2026 — 4xA100 Direct-REPL Multi-Turn <think> Distillation (v5.4)
# Fixes verified from live c3 diagnostics:
#   - Direct REPL startup (zero lake/elan/git -> 3.29s preflight PASS)
#   - Explicit gcc/g++/libc6-dev install + CudaUtils() & gpu_worker preflight
#   - Explicit use_tqdm=False + unset TQDM_DISABLE (fixes vLLM 0.10.1.1 pbar ZeroDivisionError)
#   - Isolated per-worker TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR / VLLM_CACHE_ROOT / XDG_CACHE_HOME
# ==============================================================================
set -u
set +e
set +o pipefail

JOB_START_EPOCH=$(date +%s)
export JOB_START_EPOCH
export BUDGET_SEC="${BUDGET_SEC:-19800}"
export JOB_DEADLINE=$(( JOB_START_EPOCH + BUDGET_SEC ))
export NUM_WORKERS="${NUM_WORKERS:-4}"

OUTVAR=$(env | sed -n 's/^\([A-Za-z0-9_]*_OUTPUT_DIR\)=.*/\1/p' | head -1 || true)
OUTROOT="/trisol/output"
if [ -n "${OUTVAR:-}" ]; then
  OUTROOT="${!OUTVAR}"
fi
export OUTROOT
export RESULTS_DIR="$OUTROOT/results"
export TRAJ_DIR="$OUTROOT/trajs"
export WORK_DIR="/tmp/rsi_v5_work"
mkdir -p "$RESULTS_DIR" "$TRAJ_DIR" "$WORK_DIR"

APT_RC=0
LEAN_UNPACK_RC=-1
PIP_RC=-1
VLLM_CHECK_RC=-1
PREFLIGHT_RC=-1
DL_GOEDEL_RC=-1
DL_DS_RC=-1
W0_RC=-1
W1_RC=-1
W2_RC=-1
W3_RC=-1
MERGE_RC=-1

HEARTBEAT_PID=""
W0_PID=""
W1_PID=""
W2_PID=""
W3_PID=""
CLEANED_UP=0
SEED_PKG_DIR=""

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [elapsed=$(( $(date +%s) - JOB_START_EPOCH ))s] $*"
}

sync_snapshots() {
  if [ -n "${SEED_PKG_DIR:-}" ] && [ -f "$SEED_PKG_DIR/sync_snapshots.py" ]; then
    python3 -u "$SEED_PKG_DIR/sync_snapshots.py" 2>/dev/null || true
  fi
}

start_heartbeat() {
  (
    while true; do
      sleep 120
      sync_snapshots
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] HEARTBEAT elapsed=$(( $(date +%s) - JOB_START_EPOCH ))s left=$(( JOB_DEADLINE - $(date +%s) ))s shm_free=$(df -h /dev/shm 2>/dev/null | awk 'NR==2{print $4}') tmp_free=$(df -h /tmp 2>/dev/null | awk 'NR==2{print $4}')"
    done
  ) &
  HEARTBEAT_PID=$!
}

write_exit_codes() {
  local reason="${1:-DONE}"
  cat > "$RESULTS_DIR/exit_codes.json" <<EOF
{
  "reason": "$reason",
  "job_start_epoch": $JOB_START_EPOCH,
  "elapsed_seconds": $(( $(date +%s) - JOB_START_EPOCH )),
  "budget_seconds": $BUDGET_SEC,
  "apt_rc": $APT_RC,
  "lean_unpack_rc": $LEAN_UNPACK_RC,
  "pip_rc": $PIP_RC,
  "vllm_check_rc": $VLLM_CHECK_RC,
  "preflight_rc": $PREFLIGHT_RC,
  "dl_goedel_rc": $DL_GOEDEL_RC,
  "dl_ds_rc": $DL_DS_RC,
  "w0_rc": $W0_RC,
  "w1_rc": $W1_RC,
  "w2_rc": $W2_RC,
  "w3_rc": $W3_RC,
  "merge_rc": $MERGE_RC
}
EOF
  cp -f "$RESULTS_DIR/exit_codes.json" "$OUTROOT/exit_codes.json" 2>/dev/null || true
}

finish() {
  local _rc="${1:-0}"
  local _reason="${2:-DONE}"
  if [ "$CLEANED_UP" -eq 1 ]; then
    exit 0
  fi
  CLEANED_UP=1
  log "Finishing job: rc=$_rc reason=$_reason"
  for pid in "$W0_PID" "$W1_PID" "$W2_PID" "$W3_PID"; do
    if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  if [ -n "${HEARTBEAT_PID:-}" ]; then
    kill "$HEARTBEAT_PID" 2>/dev/null || true
    wait "$HEARTBEAT_PID" 2>/dev/null || true
  fi
  sync_snapshots
  write_exit_codes "$_reason"
  if [ -n "${SEED_PKG_DIR:-}" ] && [ -f "$SEED_PKG_DIR/merge_trajs.py" ]; then
    python3 -u "$SEED_PKG_DIR/merge_trajs.py"
    MERGE_RC=$?
    write_exit_codes "$_reason"
    python3 -u "$SEED_PKG_DIR/merge_trajs.py" --manifest-only 2>/dev/null || true
  fi
  sync || true
  log "Cleanup & export complete: $(ls -lh "$RESULTS_DIR" 2>/dev/null | tr '\n' ' ')"
  exit 0
}

trap 'finish 143 TERM_INT' TERM INT
write_exit_codes "RUNNING"
start_heartbeat

log "=== [1/6] Hardware & Disk Inspection (4xA100 Distill v5.4) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /tmp /dev/shm 2>/dev/null || true
GPU_CNT=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
if [ "${GPU_CNT:-0}" -ge 4 ]; then
  export NUM_WORKERS=4
else
  export NUM_WORKERS=3
fi

SHM_AVAIL_KB=$(df -k /dev/shm 2>/dev/null | awk 'NR==2{print $4}')
DUAL_MODELS=1
if [ "${SHM_AVAIL_KB:-0}" -gt 37748736 ]; then
  export HF_HOME="/dev/shm/hf"
elif [ "${SHM_AVAIL_KB:-0}" -gt 19922944 ]; then
  export HF_HOME="/dev/shm/hf"
  DUAL_MODELS=0
else
  export HF_HOME="/tmp/hf"
  DUAL_MODELS=0
fi
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
unset TQDM_DISABLE
export VLLM_LOGGING_LEVEL=WARNING
log "HF_HOME=$HF_HOME shm_avail_kb=${SHM_AVAIL_KB:-0} dual_models=$DUAL_MODELS num_workers=$NUM_WORKERS"

log "=== [2/6] Install C/C++ Compiler (for Triton/vLLM) & Unpack Offline Lean 4.36.0 ==="
WS_ZST=$(find /trisol/input -maxdepth 5 -type f -name 'ws436_linux_full.tar.zst' 2>/dev/null | head -1 || true)
WHEELDIR=$(find /trisol/input -maxdepth 5 -type f -name 'vllm-0.10.1.1*.whl' -printf '%h\n' 2>/dev/null | head -1 || true)
SEED_GZ=$(find /trisol/input -maxdepth 5 -type f -name 'distill_seeds_v5.jsonl.gz' 2>/dev/null | head -1 || true)

if [ -z "$WS_ZST" ] || [ -z "$SEED_GZ" ]; then
  log "FATAL: missing mounted WS_ZST=$WS_ZST or SEED_GZ=$SEED_GZ"
  finish 2 "FATAL_MISSING_MOUNTED_RESOURCES"
fi
SEED_PKG_DIR=$(dirname "$SEED_GZ")
export SEED_PKG_DIR SEED_GZ
for req_f in system.md tokens.py exact_repl_verifier.py sync_snapshots.py preflight_repl.py dl_model.py distill_worker.py merge_trajs.py; do
  if [ ! -f "$SEED_PKG_DIR/$req_f" ]; then
    log "FATAL: missing $SEED_PKG_DIR/$req_f"
    finish 2 "FATAL_MISSING_PKG_FILE"
  fi
done
log "WS_ZST=$WS_ZST WHEELDIR=$WHEELDIR SEED_PKG_DIR=$SEED_PKG_DIR"

if ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1 || ! command -v zstd >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  timeout 120 apt-get update -qq > "$WORK_DIR/apt.log" 2>&1
  timeout 180 apt-get install -y -qq gcc g++ libc6-dev zstd >> "$WORK_DIR/apt.log" 2>&1
  APT_RC=$?
  log "apt-get gcc/g++/zstd rc=$APT_RC gcc=$(command -v gcc || echo NONE) g++=$(command -v g++ || echo NONE)"
fi
if ! command -v gcc >/dev/null 2>&1; then
  log "FATAL: gcc unavailable after apt-get"
  tail -n 20 "$WORK_DIR/apt.log" 2>/dev/null || true
  finish 2 "FATAL_MISSING_GCC"
fi
export CC=$(command -v gcc)
export CXX=$(command -v g++ || command -v gcc)

mkdir -p /tmp/pack_lean436
tar -I zstd -xf "$WS_ZST" -C /tmp/pack_lean436
LEAN_UNPACK_RC=$?
if [ "$LEAN_UNPACK_RC" -ne 0 ]; then
  log "FATAL: failed unpacking ws436_linux_full.tar.zst rc=$LEAN_UNPACK_RC"
  finish 3 "FATAL_LEAN_UNPACK"
fi

export LEAN_TOOLCHAIN_DIR=$(find /tmp/pack_lean436/elan/toolchains -maxdepth 1 -type d -name '*v4.36.0*' 2>/dev/null | head -1 || true)
export MATHLIB_WS="/tmp/pack_lean436/workspace"
export REPL_BIN=$(find "$MATHLIB_WS/.lake/packages" -path '*/.lake/build/bin/repl' 2>/dev/null | head -1 || true)
log "LEAN_TOOLCHAIN_DIR=$LEAN_TOOLCHAIN_DIR REPL_BIN=$REPL_BIN"
if [ ! -d "$LEAN_TOOLCHAIN_DIR" ] || [ ! -x "$REPL_BIN" ]; then
  log "FATAL: toolchain dir or repl executable missing"
  finish 3 "FATAL_MISSING_REPL_BIN"
fi

log "=== [3/6] Offline Wheelhouse Install + Triton CudaUtils & gpu_worker Preflight ==="
pip_stage() {
  local t_sec="$1"; shift
  timeout --signal=TERM --kill-after=30 "$t_sec" pip install --timeout 30 --retries 2 "$@" > "$WORK_DIR/pip.log" 2>&1
  PIP_RC=$?
  tail -n 10 "$WORK_DIR/pip.log" || true
  return 0
}

if [ -n "$WHEELDIR" ]; then
  pip_stage 300 --no-index --only-binary=:all: --find-links="$WHEELDIR" \
    "vllm==0.10.1.1" "transformers==4.57.1" "tokenizers==0.22.2" "huggingface_hub==0.36.2"
  if [ "$PIP_RC" -ne 0 ]; then
    pip_stage 420 --find-links="$WHEELDIR" --no-cache-dir --progress-bar off \
      -i https://mirrors.aliyun.com/pypi/simple/ \
      "vllm==0.10.1.1" "transformers==4.57.1" "tokenizers==0.22.2" "huggingface_hub==0.36.2"
  fi
else
  pip_stage 420 --no-cache-dir --progress-bar off \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    "vllm==0.10.1.1" "transformers==4.57.1" "tokenizers==0.22.2" "huggingface_hub==0.36.2"
fi

mkdir -p "$WORK_DIR/triton_seed"
TRITON_CACHE_DIR="$WORK_DIR/triton_seed" timeout --signal=TERM --kill-after=20 240 python3 -u -c "import os, sysconfig, torch, vllm, transformers; inc=sysconfig.get_paths()['include']; assert os.path.isfile(os.path.join(inc, 'Python.h')), f'no Python.h in {inc}'; assert transformers.__version__ == '4.57.1', f'bad tf {transformers.__version__}'; assert vllm.__version__.startswith('0.10.1'), f'bad vllm {vllm.__version__}'; assert torch.cuda.device_count() >= 1; from triton.backends.nvidia.driver import CudaUtils; CudaUtils(); import vllm.v1.worker.gpu_worker; print('VLLM_TRITON_PREFLIGHT_OK vllm=', vllm.__version__, 'tf=', transformers.__version__, 'gpus=', torch.cuda.device_count(), 'inc=', inc)"
VLLM_CHECK_RC=$?
if [ "$VLLM_CHECK_RC" -ne 0 ]; then
  log "FATAL: vllm / Triton CudaUtils / gpu_worker preflight failed"
  finish 5 "FATAL_VLLM_OR_TRITON_CC"
fi

log "=== [4/6] Phase-1 Direct-REPL Preflight Circuit-Breaker Gate (Zero lake/git) ==="
python3 -u "$SEED_PKG_DIR/preflight_repl.py"
PREFLIGHT_RC=$?
if [ "$PREFLIGHT_RC" -ne 0 ]; then
  log "FATAL: Phase-1 Lean 4.36.0 Direct-REPL preflight failed"
  finish 6 "FATAL_REPL_PREFLIGHT"
fi

log "=== [5/6] Dual-Source Model Snapshot Download into HF_HOME ($HF_HOME) ==="
python3 -u "$SEED_PKG_DIR/dl_model.py" "Goedel-LM/Goedel-Prover-V2-8B,Goedel-LM/Goedel-Prover-SFT" "$WORK_DIR/goedel_dir.txt"
DL_GOEDEL_RC=$?
if [ "$DL_GOEDEL_RC" -ne 0 ] || [ ! -s "$WORK_DIR/goedel_dir.txt" ]; then
  log "FATAL: Goedel-Prover-V2-8B download failed rc=$DL_GOEDEL_RC"
  finish 4 "FATAL_GOEDEL_DL"
fi
GOEDEL_DIR=$(cat "$WORK_DIR/goedel_dir.txt")

DS_DIR="$GOEDEL_DIR"
W1_TAG="goedel_v2_8b_w1"
if [ "$DUAL_MODELS" -eq 1 ]; then
  python3 -u "$SEED_PKG_DIR/dl_model.py" "deepseek-ai/DeepSeek-Prover-V2-7B" "$WORK_DIR/ds_dir.txt"
  DL_DS_RC=$?
  if [ "$DL_DS_RC" -eq 0 ] && [ -s "$WORK_DIR/ds_dir.txt" ]; then
    DS_DIR=$(cat "$WORK_DIR/ds_dir.txt")
    W1_TAG="ds_prover_v2_7b"
  else
    log "WARN: DeepSeek-Prover-V2-7B unavailable (rc=$DL_DS_RC); Worker 1 using Goedel-Prover-V2-8B ($W1_TAG)"
  fi
else
  DL_DS_RC=0
fi
log "GOEDEL_DIR=$GOEDEL_DIR DS_DIR=$DS_DIR W1_TAG=$W1_TAG"
df -h /dev/shm /tmp 2>/dev/null || true

log "=== [6/6] Launch Parallel A100 Workers with Isolated Triton/Inductor Caches ==="
launch_worker() {
  local wid="$1" mdir="$2" mtag="$3" temp="$4" mode="$5"
  mkdir -p "$WORK_DIR/triton_w${wid}" "$WORK_DIR/inductor_w${wid}" "$WORK_DIR/vllm_w${wid}" "$WORK_DIR/xdg_w${wid}"
  cp -rf "$WORK_DIR/triton_seed/." "$WORK_DIR/triton_w${wid}/" 2>/dev/null || true
  CUDA_VISIBLE_DEVICES="$wid" \
  TRITON_CACHE_DIR="$WORK_DIR/triton_w${wid}" \
  TORCHINDUCTOR_CACHE_DIR="$WORK_DIR/inductor_w${wid}" \
  VLLM_CACHE_ROOT="$WORK_DIR/vllm_w${wid}" \
  XDG_CACHE_HOME="$WORK_DIR/xdg_w${wid}" \
  python3 -u "$SEED_PKG_DIR/distill_worker.py" "$wid" "$mdir" "$mtag" "$temp" "$mode" > "$WORK_DIR/w${wid}.log" 2>&1 &
  LAST_LAUNCH_PID=$!
  sleep 8
}

LAST_LAUNCH_PID=""
launch_worker 0 "$GOEDEL_DIR" "goedel_v2_8b_w0" "0.68" "blind_repair"; W0_PID=$LAST_LAUNCH_PID
launch_worker 1 "$DS_DIR" "$W1_TAG" "0.78" "blind_repair"; W1_PID=$LAST_LAUNCH_PID
launch_worker 2 "$GOEDEL_DIR" "goedel_v2_8b_subgoal" "0.85" "hybrid_subgoal"; W2_PID=$LAST_LAUNCH_PID
if [ "$NUM_WORKERS" -ge 4 ]; then
  launch_worker 3 "$GOEDEL_DIR" "goedel_v2_8b_w3" "0.92" "blind_repair"; W3_PID=$LAST_LAUNCH_PID
else
  W3_RC=0
fi
log "Launched GPU workers: W0=$W0_PID W1=$W1_PID W2=$W2_PID W3=${W3_PID:-NONE}"

while true; do
  ALIVE=0
  for pid in "$W0_PID" "$W1_PID" "$W2_PID" "$W3_PID"; do
    if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
      ALIVE=$(( ALIVE + 1 ))
    fi
  done
  if [ "$ALIVE" -eq 0 ]; then
    break
  fi
  if [ "$(date +%s)" -ge $(( JOB_DEADLINE + 300 )) ]; then
    log "Past soft deadline + 300s grace; terminating remaining workers cleanly"
    for pid in "$W0_PID" "$W1_PID" "$W2_PID" "$W3_PID"; do
      if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
      fi
    done
    break
  fi
  for wid in 0 1 2 3; do
    if [ -f "$WORK_DIR/w${wid}.log" ]; then
      LAST_LN=$(tail -n 1 "$WORK_DIR/w${wid}.log" 2>/dev/null || true)
      if [ -n "$LAST_LN" ]; then
        echo "[tail-w${wid}] $LAST_LN"
      fi
    fi
  done
  sleep 60
done

wait "$W0_PID" 2>/dev/null; W0_RC=$?
wait "$W1_PID" 2>/dev/null; W1_RC=$?
wait "$W2_PID" 2>/dev/null; W2_RC=$?
if [ -n "${W3_PID:-}" ]; then
  wait "$W3_PID" 2>/dev/null; W3_RC=$?
fi
cp -f "$WORK_DIR"/w*.log "$RESULTS_DIR/" 2>/dev/null || true
log "Workers completed: W0_RC=$W0_RC W1_RC=$W1_RC W2_RC=$W2_RC W3_RC=$W3_RC"
for wid in 0 1 2 3; do
  if [ -f "$WORK_DIR/w${wid}.log" ]; then
    echo "=== TAIL w${wid}.log ==="
    tail -n 20 "$WORK_DIR/w${wid}.log" 2>/dev/null || true
  fi
done

finish 0 "ALL_WORKERS_DONE"
exit 0
