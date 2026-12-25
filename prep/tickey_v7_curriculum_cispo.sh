#!/usr/bin/env bash
# ==============================================================================
# rsi-ai4s-2026 — 4xA100 Qwen/Qwen3.5-4B Warm-Start (`cispo_gen2`) + `lean_query` & Subgoal Reverse-Curriculum CISPO RL (v7.0)
# Zero PyTRiO Spend | Zero Test Leakage | 16-Process Direct Lean 4.36.0 REPL (`lean_check` + `lean_query`)
# ==============================================================================
set -u
set +e
set +o pipefail

JOB_START_EPOCH=$(date +%s)
export JOB_START_EPOCH
export BUDGET_SEC="${BUDGET_SEC:-18000}"
export JOB_DEADLINE=$(( JOB_START_EPOCH + BUDGET_SEC ))
export LORA_RANK="${LORA_RANK:-24}"

OUTVAR=$(env | sed -n 's/^\([A-Za-z0-9_]*_OUTPUT_DIR\)=.*/\1/p' | head -1 || true)
OUTROOT="/trisol/output"
if [ -n "${OUTVAR:-}" ]; then
  OUTROOT="${!OUTVAR}"
fi
export OUTROOT
export RESULTS_DIR="$OUTROOT/results"
export TRAJ_DIR="$OUTROOT/trajs"
export WORK_DIR="/tmp/rsi_v7_work"
export IPC_DIR="/dev/shm/rsi_v7_ipc"
mkdir -p "$RESULTS_DIR" "$TRAJ_DIR" "$WORK_DIR" "$IPC_DIR"

APT_RC=0
LEAN_UNPACK_RC=-1
PIP_RC=-1
TF_CHECK_RC=-1
PREFLIGHT_REPL_RC=-1
DL_QWEN35_RC=-1
MASTER_RC=-1

HEARTBEAT_PID=""
W1_PID=""
W2_PID=""
W3_PID=""
CLEANED_UP=0
PKG_DIR=""

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [elapsed=$(( $(date +%s) - JOB_START_EPOCH ))s] $*"
}

sync_snapshots() {
  if [ -n "${PKG_DIR:-}" ] && [ -f "$PKG_DIR/sync_snapshots.py" ]; then
    python3 -u "$PKG_DIR/sync_snapshots.py" 2>/dev/null || true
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
  "tf_check_rc": $TF_CHECK_RC,
  "preflight_repl_rc": $PREFLIGHT_REPL_RC,
  "dl_qwen35_rc": $DL_QWEN35_RC,
  "master_rc": $MASTER_RC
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
  for pid in "$W1_PID" "$W2_PID" "$W3_PID" "$HEARTBEAT_PID"; do
    if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  for wf in "$WORK_DIR"/w*.log; do
    if [ -f "$wf" ]; then
      cp -f "$wf" "$RESULTS_DIR/$(basename "$wf")" 2>/dev/null || true
    fi
  done
  sync_snapshots
  write_exit_codes "$_reason"
  sync || true
  log "Cleanup & export complete: $(ls -lh "$RESULTS_DIR" 2>/dev/null | tr '\n' ' ')"
  exit 0
}

trap 'finish 143 TERM_INT' TERM INT
write_exit_codes "RUNNING"
start_heartbeat

log "=== [1/6] Hardware & Disk Inspection (4xA100 Qwen3.5-4B Warm-Start Curriculum CISPO RL v7.0) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /tmp /dev/shm 2>/dev/null || true
GPU_CNT=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
if [ "${GPU_CNT:-0}" -lt 1 ]; then
  log "FATAL: no CUDA GPUs detected"
  finish 1 "FATAL_NO_GPU"
fi
export NUM_WORKERS="$GPU_CNT"

SHM_AVAIL_KB=$(df -k /dev/shm 2>/dev/null | awk 'NR==2{print $4}')
if [ "${SHM_AVAIL_KB:-0}" -gt 16777216 ]; then
  export HF_HOME="/dev/shm/hf"
else
  export HF_HOME="/tmp/hf"
  export IPC_DIR="/tmp/rsi_v7_ipc"
  mkdir -p "$IPC_DIR"
fi
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_HUB_KERNELS=0
unset TQDM_DISABLE
log "HF_HOME=$HF_HOME IPC_DIR=$IPC_DIR num_workers=$NUM_WORKERS"

log "=== [2/6] Locate Mounted Resources (Mathlib v4.36 + V6 Champion Adapter + V7 Pkg) ==="
WS_ZST=$(find /trisol/input -type f -name 'ws436_linux_full.tar.zst' 2>/dev/null | head -1 || true)
V7_MARKER=$(find /trisol/input -type f -name 'held_in_official_293.jsonl.gz' 2>/dev/null | head -1 || true)
ADAPTER_ST=$(find /trisol/input -type f -name 'adapter_model.safetensors' 2>/dev/null | head -1 || true)
if [ -z "$WS_ZST" ] || [ -z "$V7_MARKER" ] || [ -z "$ADAPTER_ST" ]; then
  log "FATAL: missing mounted WS_ZST=$WS_ZST or V7_MARKER=$V7_MARKER or ADAPTER_ST=$ADAPTER_ST"
  finish 2 "FATAL_MISSING_MOUNTED_RESOURCES"
fi
PKG_DIR=$(dirname "$V7_MARKER")
INIT_ADAPTER_DIR=$(dirname "$ADAPTER_ST")
export PKG_DIR
export INIT_ADAPTER_DIR
log "PKG_DIR=$PKG_DIR INIT_ADAPTER_DIR=$INIT_ADAPTER_DIR"

for req_f in tokens.py system.md tools.json exact_repl_verifier.py preflight_repl.py dl_model.py qwen35_core.py v7_synth_official.py rl_worker_daemon.py master_v7_curriculum_cispo.py sync_snapshots.py sft_v6.jsonl.gz v6_golden_59.jsonl.gz rl_pool_v6.jsonl.gz held_in_official_293.jsonl.gz bench_eval50.jsonl; do
  if [ ! -f "$PKG_DIR/$req_f" ]; then
    log "FATAL: missing $PKG_DIR/$req_f"
    finish 2 "FATAL_MISSING_PKG_FILE"
  fi
done

if ! command -v gcc >/dev/null 2>&1 || ! command -v zstd >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  timeout 120 apt-get update -qq > "$WORK_DIR/apt.log" 2>&1
  timeout 180 apt-get install -y -qq gcc g++ libc6-dev zstd >> "$WORK_DIR/apt.log" 2>&1
  APT_RC=$?
  log "apt-get gcc/zstd rc=$APT_RC"
fi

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

log "=== [3/6] Install Qwen3.5-Capable Transformers (>=5.2) + PEFT + Safetensors + Optional FLA ==="
timeout --signal=TERM --kill-after=30 300 pip install --no-cache-dir --progress-bar off --timeout 30 --retries 3 \
  -i https://mirrors.aliyun.com/pypi/simple/ \
  "transformers>=5.2.0" "peft>=0.15.0" "accelerate>=1.2.0" "huggingface_hub>=0.30.0" "safetensors>=0.4.3" > "$WORK_DIR/pip.log" 2>&1
PIP_RC=$?
tail -n 12 "$WORK_DIR/pip.log" || true
timeout 90 pip install --no-cache-dir --progress-bar off \
  -i https://mirrors.aliyun.com/pypi/simple/ flash-linear-attention >> "$WORK_DIR/pip.log" 2>&1 || true
timeout 45 pip install --no-cache-dir --progress-bar off --only-binary=:all: \
  -i https://mirrors.aliyun.com/pypi/simple/ causal-conv1d >> "$WORK_DIR/pip.log" 2>&1 || true
pip uninstall -y kernels >> "$WORK_DIR/pip.log" 2>&1 || true

python3 -u -c "import torch, transformers, peft, safetensors; from transformers import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration; assert torch.cuda.device_count() >= 1; print('QWEN35_V7_STACK_OK tf=', transformers.__version__, 'peft=', peft.__version__, 'gpus=', torch.cuda.device_count())"
TF_CHECK_RC=$?
if [ "$TF_CHECK_RC" -ne 0 ]; then
  log "FATAL: Qwen3_5ForConditionalGeneration import/CUDA preflight failed"
  finish 4 "FATAL_QWEN35_STACK"
fi

log "=== [4/6] Phase-1 Direct-REPL (lean_check + lean_query) Circuit-Breaker Gate ==="
python3 -u "$PKG_DIR/preflight_repl.py"
PREFLIGHT_REPL_RC=$?
if [ "$PREFLIGHT_REPL_RC" -ne 0 ]; then
  log "FATAL: Phase-1 Lean 4.36.0 Direct-REPL preflight failed"
  finish 5 "FATAL_REPL_PREFLIGHT"
fi

log "=== [5/6] Download Qwen/Qwen3.5-4B Base Weights ==="
export MODEL_PATH_FILE="$WORK_DIR/qwen35_4b_path.txt"
python3 -u "$PKG_DIR/dl_model.py" "Qwen/Qwen3.5-4B" "$MODEL_PATH_FILE"
DL_QWEN35_RC=$?
if [ "$DL_QWEN35_RC" -ne 0 ] || [ ! -s "$MODEL_PATH_FILE" ]; then
  log "FATAL: failed downloading Qwen/Qwen3.5-4B rc=$DL_QWEN35_RC"
  finish 6 "FATAL_DL_QWEN35"
fi
log "Qwen/Qwen3.5-4B ready at $(cat "$MODEL_PATH_FILE")"

log "=== [6/6] Launch Remote Worker Daemons (W1..N-1) + Master Warm-Start Curriculum CISPO RL (W0) ==="
if [ "$NUM_WORKERS" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=1 TRITON_CACHE_DIR="$WORK_DIR/triton_w1" XDG_CACHE_HOME="$WORK_DIR/xdg_w1" \
    python3 -u "$PKG_DIR/rl_worker_daemon.py" 1 > "$WORK_DIR/w1.log" 2>&1 &
  W1_PID=$!
fi
if [ "$NUM_WORKERS" -ge 3 ]; then
  CUDA_VISIBLE_DEVICES=2 TRITON_CACHE_DIR="$WORK_DIR/triton_w2" XDG_CACHE_HOME="$WORK_DIR/xdg_w2" \
    python3 -u "$PKG_DIR/rl_worker_daemon.py" 2 > "$WORK_DIR/w2.log" 2>&1 &
  W2_PID=$!
fi
if [ "$NUM_WORKERS" -ge 4 ]; then
  CUDA_VISIBLE_DEVICES=3 TRITON_CACHE_DIR="$WORK_DIR/triton_w3" XDG_CACHE_HOME="$WORK_DIR/xdg_w3" \
    python3 -u "$PKG_DIR/rl_worker_daemon.py" 3 > "$WORK_DIR/w3.log" 2>&1 &
  W3_PID=$!
fi

CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR="$WORK_DIR/triton_w0" XDG_CACHE_HOME="$WORK_DIR/xdg_w0" \
  python3 -u "$PKG_DIR/master_v7_curriculum_cispo.py"
MASTER_RC=$?
log "Master exited with rc=$MASTER_RC"
for wf in "$WORK_DIR"/w*.log; do
  if [ -f "$wf" ]; then
    cp -f "$wf" "$RESULTS_DIR/$(basename "$wf")" 2>/dev/null || true
  fi
done

if [ "$MASTER_RC" -ne 0 ]; then
  finish "$MASTER_RC" "MASTER_NONZERO_RC"
fi
finish 0 "ALL_DONE"
