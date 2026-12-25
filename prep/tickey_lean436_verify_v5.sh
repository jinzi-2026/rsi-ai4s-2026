#!/usr/bin/env bash
# ==============================================================================
# rsi-ai4s-2026 (lean_prover) — Tickey 1x A100-80GB Verify Pipeline v5
#
# Strict compliance with D:\agnes-rsi-report\GEMINI.md & AGENTS.md:
#   1. set -u; set +e; set +o pipefail (defeat container errexit/pipefail)
#   2. JOB_START_EPOCH budget tracking from pod start
#   3. ALWAYS write results/exit_codes.json and ALWAYS `exit 0` so __tkx exports
#   4. 20-sample plaintext diagnostic (A/B test --memory=6144 vs no flag)
#   5. Hard circuit-breaker: if first 50 proofs have ok==0, stop loop immediately
#   6. Pure LF, <55 KB, clean kill+wait of heartbeat loop
#   7. Empirical c3 note: /dev/shm is only 16G while / has 558G free -> HF_HOME=/tmp/hf
# ==============================================================================
set -u
set +e
set +o pipefail

JOB_START_EPOCH=$(date +%s)
export JOB_START_EPOCH

OUTVAR=$(env | sed -n 's/^\([A-Za-z0-9_]*_OUTPUT_DIR\)=.*/\1/p' | head -1 || true)
OUTROOT="/tmp/output"
if [ -n "${OUTVAR:-}" ]; then
  OUTROOT="${!OUTVAR}"
fi
export OUTROOT
export RESULTS_DIR="$OUTROOT/results"
mkdir -p "$RESULTS_DIR"

export WORK_DIR="/tmp/rsi_lean436"
mkdir -p "$WORK_DIR" /tmp/bin
export PATH="/tmp/bin:$PATH"
export HF_HOME="/tmp/hf"
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1
export TRANSFORMERS_VERBOSITY=error
export BUDGET_HOURS="${BUDGET_HOURS:-3.0}"
export MAX_VERIFY="${MAX_VERIFY:-0}"
export VERIFY_WORKERS="${VERIFY_WORKERS:-8}"

# Per-stage exit codes (written to results/exit_codes.json at exit)
APT_RC=-1
PIP_OFFLINE_RC=-1
PYARROW_RC=-1
ELAN_RC=-1
SETUP_RC=-1
SMOKE_RC=-1
VERIFY_RC=-1

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

HEARTBEAT_PID=""
start_heartbeat() {
  (
    while true; do
      sleep 120
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] HEARTBEAT elapsed=$(( $(date +%s) - JOB_START_EPOCH ))s df_tmp=$(df -h /tmp 2>/dev/null | awk 'NR==2{print $4}') df_shm=$(df -h /dev/shm 2>/dev/null | awk 'NR==2{print $4}')"
    done
  ) &
  HEARTBEAT_PID=$!
}

write_exit_codes() {
  cat > "$RESULTS_DIR/exit_codes.json" <<EOF
{
  "job_start_epoch": $JOB_START_EPOCH,
  "elapsed_seconds": $(( $(date +%s) - JOB_START_EPOCH )),
  "apt_rc": $APT_RC,
  "pip_offline_rc": $PIP_OFFLINE_RC,
  "pyarrow_rc": $PYARROW_RC,
  "elan_rc": $ELAN_RC,
  "setup_rc": $SETUP_RC,
  "smoke_rc": $SMOKE_RC,
  "verify_rc": $VERIFY_RC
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

log "=== [1/4] Environment & System Tools ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nproc || true
df -h / /tmp /dev/shm "$OUTROOT" 2>/dev/null || df -h

if ! command -v curl >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq > "$WORK_DIR/apt.log" 2>&1
  apt-get install -y -qq curl git ca-certificates >> "$WORK_DIR/apt.log" 2>&1
  APT_RC=$?
  log "apt-get rc=$APT_RC"
  tail -n 5 "$WORK_DIR/apt.log" 2>/dev/null || true
else
  APT_RC=0
fi

log "curl=$(command -v curl || echo MISSING) git=$(command -v git || echo MISSING)"

log "=== [2/4] Offline Wheelhouse + pyarrow ==="
WHEEL_DIR=""
for cand in /trisol/input/models/model-1 /trisol/input/models/model-0; do
  if [ -d "$cand" ] && ls "$cand"/*.whl >/dev/null 2>&1; then
    WHEEL_DIR="$cand"
    break
  fi
done
if [ -n "$WHEEL_DIR" ]; then
  python3 -m pip install -q --no-index --find-links "$WHEEL_DIR" \
    "huggingface_hub==0.36.2" "tokenizers==0.22.2" "safetensors" \
    > "$WORK_DIR/pip_offline.log" 2>&1
  PIP_OFFLINE_RC=$?
  log "offline pip rc=$PIP_OFFLINE_RC"
fi

python3 -c "import pyarrow.parquet" 2>/dev/null
if [ $? -eq 0 ]; then
  PYARROW_RC=0
else
  python3 -m pip install -q --no-cache-dir --timeout 45 --retries 3 \
    -i https://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com \
    pyarrow > "$WORK_DIR/pip_pa.log" 2>&1
  PYARROW_RC=$?
  log "pip pyarrow rc=$PYARROW_RC"
fi

log "=== [3/4] Install elan + Lean 4.36.0 + Mathlib v4.36.0 ==="
export ELAN_HOME="/tmp/elan"
export PATH="$ELAN_HOME/bin:$PATH"
export MATHLIB_WS="$WORK_DIR/ws436"
mkdir -p "$MATHLIB_WS"

python3 -u - <<'PY'
import os, shutil, subprocess, tarfile, urllib.request
from pathlib import Path

elan_home = Path(os.environ["ELAN_HOME"])
if (elan_home / "bin" / "elan").exists():
    print("elan already installed", flush=True)
    raise SystemExit(0)

urls = [
    "https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz",
    "https://ghproxy.net/https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz",
]
tgz = Path("/tmp/elan.tgz")
for u in urls:
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp, tgz.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if tgz.stat().st_size > 100_000:
            break
    except Exception as exc:
        print("elan dl fail:", u, type(exc).__name__, str(exc)[:100], flush=True)

if not tgz.exists() or tgz.stat().st_size <= 100_000:
    raise SystemExit(1)

with tarfile.open(tgz, "r:gz") as tf:
    tf.extractall("/tmp")
tgz.unlink(missing_ok=True)
init_bin = Path("/tmp/elan-init")
init_bin.chmod(0o755)
proc = subprocess.run(
    [str(init_bin), "-y", "--no-modify-path", "--default-toolchain", "none"],
    env=dict(os.environ, ELAN_HOME=str(elan_home)),
    capture_output=True, text=True, timeout=60,
)
init_bin.unlink(missing_ok=True)
print("elan-init rc:", proc.returncode, flush=True)
raise SystemExit(proc.returncode)
PY
ELAN_RC=$?
log "elan rc=$ELAN_RC"

LEAN_OK=0
if [ $ELAN_RC -eq 0 ] && command -v elan >/dev/null 2>&1; then
  cat > "$MATHLIB_WS/lean-toolchain" <<'EOF'
leanprover/lean4:v4.36.0
EOF
  cat > "$MATHLIB_WS/lakefile.toml" <<'EOF'
name = "LeanProverWorkspace"

[[require]]
name = "mathlib"
git = "https://github.com/leanprover-community/mathlib4.git"
rev = "v4.36.0"
EOF
  (
    cd "$MATHLIB_WS" || exit 1
    elan toolchain install leanprover/lean4:v4.36.0 > "$WORK_DIR/elan_tc.log" 2>&1
    tc_rc=$?
    echo "elan toolchain install rc=$tc_rc"
    [ $tc_rc -eq 0 ] || exit $tc_rc
    lake update > "$WORK_DIR/lake_update.log" 2>&1
    lu_rc=$?
    echo "lake update rc=$lu_rc"
    [ $lu_rc -eq 0 ] || exit $lu_rc
    lake exe cache get > "$WORK_DIR/cache_get.log" 2>&1
    cg_rc=$?
    echo "lake exe cache get rc=$cg_rc"
    tail -n 5 "$WORK_DIR/cache_get.log"
    [ $cg_rc -eq 0 ] || exit $cg_rc
    lean --version
  )
  SETUP_RC=$?
  log "setup_mathlib_436 rc=$SETUP_RC"
  if [ $SETUP_RC -eq 0 ]; then
    printf 'import Mathlib\nset_option maxHeartbeats 400000\nopen Real Nat Finset BigOperators\ntheorem sdk_smoke_test : (2 : ℕ) + 2 = 4 := by norm_num\n#print axioms sdk_smoke_test\n' \
      | (cd "$MATHLIB_WS" && lake env lean --stdin) > "$RESULTS_DIR/lean436_smoke.txt" 2>&1
    SMOKE_RC=$?
    if [ $SMOKE_RC -eq 0 ] && ! grep -q "error:" "$RESULTS_DIR/lean436_smoke.txt"; then
      LEAN_OK=1
      log "Lean 4.36.0 + Mathlib v4.36.0 smoke test PASSED"
    else
      log "Lean 4.36.0 smoke test FAILED (rc=$SMOKE_RC)"
      head -n 20 "$RESULTS_DIR/lean436_smoke.txt"
    fi
  fi
fi

echo "{\"elan_rc\": $ELAN_RC, \"setup_rc\": $SETUP_RC, \"smoke_rc\": $SMOKE_RC, \"lean_ok\": $LEAN_OK}" > "$RESULTS_DIR/env_status.json"

log "=== [4/4] Diagnostic A/B (20 samples) + Circuit-Breaker Verified Run ==="
cat > "$WORK_DIR/verify_goedel_v5.py" <<'PY'
import json, os, re, subprocess, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HEADER = "import Mathlib\nset_option maxHeartbeats 400000\nopen Real Nat Finset BigOperators\n"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
EXCLUDED_THMS = {
    "lean_workbook_45540",
    "lean_workbook_49288",
    "lean_workbook_plus_14397",
    "lean_workbook_plus_51504",
    "lean_workbook_plus_76401",
}
FINAL_FORBIDDEN = re.compile(
    r"\b(?:sorry|admit|native_decide|axiom|unsafe|implemented_by|extern|opaque|run_tac|elab|macro|syntax)\b|#eval\b|\bdecide!"
)
REJECT_CHARS = ['"', '`', '«', '»', '/--', '/-!']
STMT_END = re.compile(r":=\s*(?:by\s+)?sorry\s*$")
THM_START = re.compile(r"(?:^|\n)\s*(theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b")
LEADING_BY = re.compile(r"^\s*(?:by(?![\w'.!?])\s*)?")
AXIOM_LINE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]")

def find_parquet():
    root = Path("/trisol/input/models")
    if root.exists():
        hits = list(root.rglob("*.parquet"))
        if hits:
            return str(hits[0])
    raise FileNotFoundError("Goedel parquet not found under /trisol/input/models")

def split_full_proof(full_proof: str):
    if not isinstance(full_proof, str) or not full_proof.strip():
        return "", "", ""
    m = THM_START.search(full_proof)
    if not m:
        return "", "", ""
    start = m.start(1)
    thm_name = m.group(2)
    decl = full_proof[start:]
    idx = decl.find(":= by")
    if idx < 0:
        return thm_name, "", ""
    stmt = decl[:idx].rstrip() + " := by sorry"
    body = decl[idx + len(":= by"):]
    return thm_name, stmt, body

def static_check(thm_name: str, stmt: str, proof: str):
    if thm_name in EXCLUDED_THMS:
        return False, "excluded_minif2f_overlap"
    if not stmt or not STMT_END.search(stmt):
        return False, "bad_statement_end"
    body = LEADING_BY.sub("", (proof or "").strip("\r\n"), count=1).rstrip()
    if not body.strip():
        return False, "empty_proof"
    if len(body) > 20000:
        return False, "proof_too_long"
    m = FINAL_FORBIDDEN.search(body)
    if m:
        return False, f"forbidden:{m.group(0)}"
    for ch in REJECT_CHARS:
        if ch in body:
            return False, f"rejected_char:{ch}"
    return True, proof.rstrip()

def load_rows():
    import pyarrow.parquet as pq_mod
    pq = find_parquet()
    tbl = pq_mod.read_table(pq)
    data = tbl.to_pydict()
    n = tbl.num_rows
    pids = data.get("problem_id") or [f"goedel_{i:05d}" for i in range(n)]
    fulls = data.get("full_proof") or data.get("proof") or [""] * n
    rows = []
    for i in range(n):
        thm_name, stmt, proof_body = split_full_proof(fulls[i])
        ok, res = static_check(thm_name, stmt, proof_body)
        rec_id = str(pids[i] or f"goedel_{i:05d}")
        rows.append((rec_id, thm_name, stmt, res if ok else "", ok, "" if ok else res))
    return rows

def run_lean(src: str, ws: str, timeout_s: int, use_mem_flag: bool):
    cmd = ["lake", "env", "lean"]
    if use_mem_flag:
        cmd.append("--memory=6144")
    cmd.append("--stdin")
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            input=src,
            cwd=ws,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout_s,
        )
        return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or ""), time.time() - t0
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT", time.time() - t0
    except Exception as exc:
        return -98, f"EXC:{type(exc).__name__}:{exc}", time.time() - t0

def make_src(thm_name: str, stmt: str, body: str) -> str:
    spliced = STMT_END.sub(lambda _m: ":= by" + body, stmt, count=1)
    return f"{HEADER}\n{spliced}\n" + (f"\n#print axioms {thm_name}\n" if thm_name else "")

def verify_one(item, ws: str, timeout_s: int, use_mem_flag: bool):
    rec_id, thm_name, stmt, body = item
    src = make_src(thm_name, stmt, body)
    rc, out, dt = run_lean(src, ws, timeout_s, use_mem_flag)
    if rc == -99:
        return rec_id, False, "timeout", [], dt, out[:240]
    if rc == -98:
        return rec_id, False, "exc", [], dt, out[:240]
    if rc != 0:
        err = next((ln.strip()[:200] for ln in out.splitlines() if "error" in ln.lower()), out.strip().replace("\n", " ")[:200])
        return rec_id, False, f"lean_error:{err}", [], dt, out[:240]
    if "declaration uses 'sorry'" in out:
        return rec_id, False, "uses_sorry", [], dt, out[:240]
    axioms = []
    am = AXIOM_LINE.search(out)
    if am:
        axioms = [a.strip() for a in am.group(1).split(",") if a.strip()]
        bad = [a for a in axioms if a not in ALLOWED_AXIOMS]
        if bad:
            return rec_id, False, f"bad_axioms:{','.join(bad)}", axioms, dt, out[:240]
    return rec_id, True, "ok", axioms, dt, ""

def main():
    results_dir = Path(os.environ["RESULTS_DIR"])
    ws = os.environ["MATHLIB_WS"]
    lean_ok = os.environ.get("LEAN_OK", "0") == "1"
    workers = int(os.environ.get("VERIFY_WORKERS", "8"))
    max_verify = int(os.environ.get("MAX_VERIFY", "0"))
    budget_s = float(os.environ.get("BUDGET_HOURS", "3.0")) * 3600.0
    job_start = float(os.environ.get("JOB_START_EPOCH", str(time.time())))
    # Reserve 15 minutes for wrap-up & __tkx export
    deadline = job_start + max(600.0, budget_s - 900.0)
    t_start = time.time()

    rows = load_rows()
    static_stats = Counter()
    valid_items = []
    for rec_id, thm_name, stmt, body, ok, reason in rows:
        if ok:
            static_stats["ok"] += 1
            valid_items.append((rec_id, thm_name, stmt, body))
        else:
            static_stats[reason] += 1
    print("Static filter:", dict(static_stats.most_common()), flush=True)
    (results_dir / "static_stats.json").write_text(
        json.dumps({"total": len(rows), "static_ok": len(valid_items), "reasons": dict(static_stats)}, indent=2),
        encoding="utf-8",
    )

    if not lean_ok or not valid_items:
        print("Lean 4.36.0 not ready or no valid items; stopping cleanly.", flush=True)
        return

    # --- STEP A/B: 20-sample diagnostic comparing --memory=6144 vs no flag ---
    diag_mem = []
    diag_nom = []
    ok_mem = 0
    ok_nom = 0
    for it in valid_items[:20]:
        rid, ok_m, r_m, _ax_m, dt_m, t_m = verify_one(it, ws, 90, True)
        ok_mem += int(ok_m)
        diag_mem.append({"id": rid, "ok": ok_m, "reason": r_m[:200], "sec": round(dt_m, 2), "tail": t_m[:200]})
        _, ok_n, r_n, _ax_n, dt_n, t_n = verify_one(it, ws, 90, False)
        ok_nom += int(ok_n)
        diag_nom.append({"id": rid, "ok": ok_n, "reason": r_n[:200], "sec": round(dt_n, 2), "tail": t_n[:200]})
        print(f"DIAG {rid}: mem_ok={ok_m}({dt_m:.1f}s) nom_ok={ok_n}({dt_n:.1f}s) | {r_m[:120] if not ok_m else 'OK'}", flush=True)

    use_mem_flag = (ok_mem >= ok_nom and ok_mem > 0)
    ab = {
        "n_samples": min(20, len(valid_items)),
        "ok_with_memory_6144": ok_mem,
        "ok_without_memory_flag": ok_nom,
        "chosen_use_mem_flag": use_mem_flag,
        "first_with_mem": diag_mem[0] if diag_mem else None,
        "first_without_mem": diag_nom[0] if diag_nom else None,
    }
    print("AB FLAG TEST:", json.dumps(ab, ensure_ascii=False), flush=True)
    (results_dir / "ab_flag_test.json").write_text(json.dumps(ab, ensure_ascii=False, indent=2), encoding="utf-8")
    (results_dir / "diag_20.json").write_text(
        json.dumps({"use_mem_flag": use_mem_flag, "ok_mem": ok_mem, "ok_nom": ok_nom, "mem_items": diag_mem, "nom_items": diag_nom}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # --- STEP C: Full run with 50-sample ok==0 circuit-breaker ---
    if max_verify > 0:
        valid_items = valid_items[:max_verify]

    ok_path = results_dir / "goedel_verified_436.jsonl"
    rej_path = results_dir / "goedel_rejected_436.jsonl"
    reasons = Counter()
    raw_reasons = Counter()
    n_ok = 0
    n_rej = 0
    breaker_tripped = False

    print(f"Starting verification: {len(valid_items)} items, workers={workers}, use_mem_flag={use_mem_flag}", flush=True)
    with ok_path.open("w", encoding="utf-8") as fok, rej_path.open("w", encoding="utf-8") as frej:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {}
            idx = 0
            while (idx < len(valid_items) or futs) and not breaker_tripped:
                while idx < len(valid_items) and len(futs) < workers * 2 and time.time() < deadline and not breaker_tripped:
                    it = valid_items[idx]
                    futs[pool.submit(verify_one, it, ws, 90, use_mem_flag)] = it
                    idx += 1
                if not futs:
                    break
                done = next(as_completed(list(futs.keys())))
                it = futs.pop(done)
                rec_id, ok, reason, axioms, dt, _tail = done.result()
                if ok:
                    n_ok += 1
                    reasons["ok"] += 1
                    fok.write(json.dumps({"id": rec_id, "statement": it[2], "reference_proof": it[3], "axioms": axioms, "sec": round(dt, 2)}, ensure_ascii=False) + "\n")
                else:
                    n_rej += 1
                    key = reason.split(":", 1)[0]
                    reasons[key] += 1
                    raw_reasons[reason[:180]] += 1
                    frej.write(json.dumps({"id": rec_id, "reason": reason, "sec": round(dt, 2)}, ensure_ascii=False) + "\n")
                tot = n_ok + n_rej
                if tot == 50 and n_ok == 0:
                    breaker_tripped = True
                    cb = {"tripped_at": tot, "top_errors": dict(raw_reasons.most_common(10))}
                    (results_dir / "circuit_breaker.json").write_text(json.dumps(cb, ensure_ascii=False, indent=2), encoding="utf-8")
                    print("CIRCUIT BREAKER TRIPPED (50/50 failed):", json.dumps(cb, ensure_ascii=False), flush=True)
                elif tot % 100 == 0:
                    fok.flush()
                    frej.flush()
                    print(f"[verify {tot}/{len(valid_items)}] ok={n_ok} rej={n_rej} rate={n_ok/tot:.3f} elapsed={time.time()-t_start:.1f}s", flush=True)

    summary = {
        "total_input": len(rows),
        "static_ok": len(valid_items),
        "use_mem_flag": use_mem_flag,
        "breaker_tripped": breaker_tripped,
        "verified_attempted": n_ok + n_rej,
        "verified_ok": n_ok,
        "verified_rejected": n_rej,
        "pass_rate_of_attempted": round(n_ok / (n_ok + n_rej), 4) if (n_ok + n_rej) else 0.0,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "reason_counts": dict(reasons.most_common()),
        "top_raw_errors": dict(raw_reasons.most_common(10)),
    }
    (results_dir / "verify_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERIFY SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
PY

export LEAN_OK
python3 -u "$WORK_DIR/verify_goedel_v5.py"
VERIFY_RC=$?
log "verify_goedel_v5.py rc=$VERIFY_RC"
ls -lh "$RESULTS_DIR"

# ALWAYS exit 0 so tickey --export __tkx runs unconditionally!
exit 0
