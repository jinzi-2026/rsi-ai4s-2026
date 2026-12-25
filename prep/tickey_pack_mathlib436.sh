#!/usr/bin/env bash
# ==============================================================================
# rsi-ai4s-2026 — Pack Reusable Lean 4.36.0 + Mathlib v4.36.0 + REPL v4.36.0
# into permanent Tickey resource `g-u040a622a-mathlib-v4360`
#
# Outputs written to $OUTROOT (registered as resource version 1):
#   1. lean-4.36.0-windows.tar.zst  (~616 MB, official Windows Lean 4.36.0)
#   2. ws436_portable_oleans.tar.zst (OS-independent .olean/.ilean/.c/.trace +
#      lake-manifest.json + REPL v4.36.0 source; excludes Linux ELF .o/.a/bin)
#   3. ws436_linux_full.tar.zst     (full Linux workspace incl. compiled REPL
#      + elan toolchain v4.36.0 for 10-second offline mount on future Tickey jobs)
#   4. manifest.json & exit_codes.json
#
# Strict compliance with D:\agnes-rsi-report\GEMINI.md & AGENTS.md:
#   - set -u; set +e; set +o pipefail
#   - Pure LF, <55 KB, clean kill+wait of heartbeat loop, writes exit_codes.json, exit 0
# ==============================================================================
set -u
set +e
set +o pipefail

JOB_START_EPOCH=$(date +%s)
export JOB_START_EPOCH

OUTVAR=$(env | sed -n 's/^\([A-Za-z0-9_]*_OUTPUT_DIR\)=.*/\1/p' | head -1 || true)
OUTROOT="/trisol/output"
if [ -n "${OUTVAR:-}" ]; then
  OUTROOT="${!OUTVAR}"
fi
export OUTROOT
mkdir -p "$OUTROOT"

export WORK_DIR="/tmp/pack_lean436"
mkdir -p "$WORK_DIR"

APT_RC=-1
ELAN_RC=-1
WIN_DL_RC=-1
WS_RC=-1
SMOKE_RC=-1
PACK_RC=-1

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

HEARTBEAT_PID=""
start_heartbeat() {
  (
    while true; do
      sleep 60
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] HEARTBEAT elapsed=$(( $(date +%s) - JOB_START_EPOCH ))s df_tmp=$(df -h /tmp 2>/dev/null | awk 'NR==2{print $4}') out_used=$(du -sh "$OUTROOT" 2>/dev/null | awk '{print $1}')"
    done
  ) &
  HEARTBEAT_PID=$!
}

write_exit_codes() {
  cat > "$OUTROOT/exit_codes.json" <<EOF
{
  "job_start_epoch": $JOB_START_EPOCH,
  "elapsed_seconds": $(( $(date +%s) - JOB_START_EPOCH )),
  "apt_rc": $APT_RC,
  "elan_rc": $ELAN_RC,
  "win_dl_rc": $WIN_DL_RC,
  "ws_rc": $WS_RC,
  "smoke_rc": $SMOKE_RC,
  "pack_rc": $PACK_RC
}
EOF
}

cleanup() {
  if [ -n "${HEARTBEAT_PID:-}" ]; then
    kill "$HEARTBEAT_PID" 2>/dev/null || true
    wait "$HEARTBEAT_PID" 2>/dev/null || true
  fi
  write_exit_codes
  sync || true
}
trap cleanup EXIT
start_heartbeat

log "=== [1/4] Install curl, git, zstd ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq > "$WORK_DIR/apt.log" 2>&1
apt-get install -y -qq curl git ca-certificates zstd >> "$WORK_DIR/apt.log" 2>&1
APT_RC=$?
log "apt-get rc=$APT_RC curl=$(command -v curl || echo NO) git=$(command -v git || echo NO) zstd=$(command -v zstd || echo NO)"

log "=== [2/4] Download Official lean-4.36.0-windows.tar.zst ==="
WIN_OUT="$OUTROOT/lean-4.36.0-windows.tar.zst"
for u in \
  "https://releases.lean-lang.org/lean4/v4.36.0/lean-4.36.0-windows.tar.zst" \
  "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-windows.tar.zst"
do
  log "Downloading Windows toolchain from $u"
  curl -fL --retry 3 --connect-timeout 20 -o "$WIN_OUT" "$u"
  rc=$?
  if [ $rc -eq 0 ] && [ -f "$WIN_OUT" ] && [ "$(stat -c%s "$WIN_OUT" 2>/dev/null || echo 0)" -gt 200000000 ]; then
    WIN_DL_RC=0
    log "Windows toolchain downloaded: $(ls -lh "$WIN_OUT")"
    break
  fi
done

log "=== [3/4] Build Exact rsijudge LeanProverWorkspace (Mathlib v4.36.0 + REPL v4.36.0) ==="
export ELAN_HOME="$WORK_DIR/elan"
export PATH="$ELAN_HOME/bin:$PATH"
export MATHLIB_WS="$WORK_DIR/workspace"
mkdir -p "$MATHLIB_WS"

python3 -u - <<'PY'
import os, shutil, subprocess, tarfile, urllib.request
from pathlib import Path
elan_home = Path(os.environ["ELAN_HOME"])
tgz = Path("/tmp/elan.tgz")
for u in [
    "https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz",
    "https://ghproxy.net/https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz",
]:
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as r, tgz.open("wb") as f:
            shutil.copyfileobj(r, f)
        if tgz.stat().st_size > 100000:
            break
    except Exception as e:
        print("elan dl retry:", e, flush=True)
with tarfile.open(tgz, "r:gz") as tf:
    tf.extractall("/tmp")
tgz.unlink(missing_ok=True)
init_bin = Path("/tmp/elan-init")
init_bin.chmod(0o755)
p = subprocess.run([str(init_bin), "-y", "--no-modify-path", "--default-toolchain", "none"],
                   env=dict(os.environ, ELAN_HOME=str(elan_home)), capture_output=True, text=True, timeout=60)
init_bin.unlink(missing_ok=True)
raise SystemExit(p.returncode)
PY
ELAN_RC=$?
log "elan rc=$ELAN_RC"

if [ $ELAN_RC -eq 0 ]; then
  cat > "$MATHLIB_WS/lean-toolchain" <<'EOF'
leanprover/lean4:v4.36.0
EOF
  cat > "$MATHLIB_WS/lakefile.toml" <<'EOF'
name = "LeanProverWorkspace"

[[require]]
name = "mathlib"
git = "https://github.com/leanprover-community/mathlib4.git"
rev = "v4.36.0"

[[require]]
name = "REPL"
git = "https://github.com/leanprover-community/repl.git"
rev = "v4.36.0"
EOF
  (
    cd "$MATHLIB_WS" || exit 1
    elan toolchain install leanprover/lean4:v4.36.0 || exit 2
    lake update || exit 3
    lake exe cache get || exit 4
    lake build REPL/repl || exit 5
  )
  WS_RC=$?
  log "workspace build rc=$WS_RC"

  if [ $WS_RC -eq 0 ]; then
    REPL_BIN=$(find "$MATHLIB_WS/.lake/packages" -path '*/.lake/build/bin/repl' | head -1)
    log "REPL_BIN=$REPL_BIN"
    printf '{"cmd": "import Mathlib\\nset_option maxHeartbeats 400000\\nopen Real Nat Finset BigOperators\\ntheorem t : (2 : ℕ) + 2 = 4 := by norm_num"}\n\n' \
      | (cd "$MATHLIB_WS" && lake env "$REPL_BIN") > "$OUTROOT/repl_smoke.json" 2>&1
    SMOKE_RC=$?
    log "REPL smoke rc=$SMOKE_RC out=$(head -c 300 "$OUTROOT/repl_smoke.json")"
  fi
fi

log "=== [4/4] Pack Portable Oleans + Full Linux Bundle into $OUTROOT ==="
if [ $WS_RC -eq 0 ]; then
  # 1. Full Linux bundle (workspace + elan toolchain v4.36.0) for 10s offline mount on future Tickey jobs
  tar -C "$WORK_DIR" -I "zstd -3 -T4" -cf "$OUTROOT/ws436_linux_full.tar.zst" elan workspace
  r1=$?
  # 2. Portable cross-OS workspace (excludes .git, Linux ELF bin/, *.o, *.a so Windows builds only REPL.exe in 15s)
  tar -C "$MATHLIB_WS" \
    --exclude='.git' \
    --exclude='*/.lake/build/bin' \
    --exclude='*.o' \
    --exclude='*.o.export' \
    --exclude='*.a' \
    -I "zstd -3 -T4" \
    -cf "$OUTROOT/ws436_portable_oleans.tar.zst" .
  r2=$?
  if [ $r1 -eq 0 ] && [ $r2 -eq 0 ]; then
    PACK_RC=0
  else
    PACK_RC=1
  fi
fi

python3 -u - <<'PY'
import hashlib, json, os
from pathlib import Path
out = Path(os.environ["OUTROOT"])
files = {}
for p in sorted(out.glob("*")):
    if p.is_file() and p.name != "manifest.json":
        h = hashlib.sha256()
        with p.open("rb") as f:
            while True:
                b = f.read(4 * 1024 * 1024)
                if not b: break
                h.update(b)
        files[p.name] = {"size_bytes": p.stat().st_size, "sha256": h.hexdigest()}
(out / "manifest.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
print("MANIFEST:", json.dumps(files, indent=2), flush=True)
PY

ls -lh "$OUTROOT"
exit 0
