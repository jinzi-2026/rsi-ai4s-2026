#!/usr/bin/env bash
# ==============================================================================
# rsi-ai4s-2026 (lean_prover) — Tickey 1x A100-80GB Prep & Verification v3
#
# Fixes from v2 (job 2134493762552856576, 2.85 CNY):
#   1. Install `curl` (and ensure `git`) via apt-get (with static-curl urllib
#      fallback) + use explicit git URL for mathlib4 in lakefile.toml
#   2. Parse Goedel parquet schema ['problem_id', 'full_proof'] properly by
#      splitting theorem statement from tactic body on `:= by` and stripping
#      the 5 known miniF2F overlaps
#   3. Keep offline wheelhouse fast for Stage 2-4; only upgrade transformers
#      for Qwen3.5-4B (qwen3_5) in Stage 5 AFTER Lean verification finishes
# ==============================================================================
set -u
set +e
set +o pipefail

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
export RUN_QWEN_SMOKE="${RUN_QWEN_SMOKE:-1}"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

log "=== [1/5] Environment, System Tools & Mounted Resources ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nproc || true
df -h / /tmp /dev/shm "$OUTROOT" 2>/dev/null || df -h

# Ensure curl and git exist (required by lake update and lake exe cache get)
if ! command -v curl >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
  log "curl/git missing; attempting apt-get install"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq > "$WORK_DIR/apt.log" 2>&1
  apt-get install -y -qq curl git ca-certificates >> "$WORK_DIR/apt.log" 2>&1
  log "apt-get rc=$?"
  tail -n 10 "$WORK_DIR/apt.log" 2>/dev/null || true
fi

if ! command -v curl >/dev/null 2>&1; then
  log "curl still missing; downloading static curl binary via Python urllib"
  python3 -u - <<'PY'
import urllib.request, os
from pathlib import Path
dst = Path("/tmp/bin/curl")
for u in [
    "https://github.com/moparisthebest/static-curl/releases/latest/download/curl-amd64",
    "https://ghproxy.net/https://github.com/moparisthebest/static-curl/releases/latest/download/curl-amd64",
]:
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, dst.open("wb") as f:
            f.write(r.read())
        if dst.stat().st_size > 1_000_000:
            dst.chmod(0o755)
            print("static curl saved:", dst, dst.stat().st_size, flush=True)
            break
    except Exception as exc:
        print("static curl fail:", u, type(exc).__name__, str(exc)[:100], flush=True)
PY
fi

log "curl=$(command -v curl || echo MISSING) git=$(command -v git || echo MISSING)"

HEARTBEAT_PID=""
start_heartbeat() {
  (
    while true; do
      sleep 120
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] HEARTBEAT df_tmp=$(df -h /tmp 2>/dev/null | awk 'NR==2{print $4}') df_shm=$(df -h /dev/shm 2>/dev/null | awk 'NR==2{print $4}')"
    done
  ) &
  HEARTBEAT_PID=$!
}
cleanup() {
  if [ -n "${HEARTBEAT_PID:-}" ]; then
    kill "$HEARTBEAT_PID" 2>/dev/null || true
    wait "$HEARTBEAT_PID" 2>/dev/null || true
  fi
  sync || true
}
trap cleanup EXIT
start_heartbeat

log "=== [2/5] Offline Wheelhouse + pyarrow ==="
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
  log "offline pip rc=$?"
fi
python3 -c "import pyarrow.parquet" 2>/dev/null
if [ $? -ne 0 ]; then
  python3 -m pip install -q --no-cache-dir --timeout 45 --retries 3 \
    -i https://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com \
    pyarrow > "$WORK_DIR/pip_pa.log" 2>&1
  log "pip pyarrow rc=$?"
fi
python3 -c "import pyarrow.parquet; print('pyarrow OK')" || log "WARNING: pyarrow unavailable"

log "=== [3/5] Install elan + Lean 4.36.0 + Mathlib v4.36.0 Workspace ==="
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
    tail -n 5 "$WORK_DIR/elan_tc.log"
    [ $tc_rc -eq 0 ] || exit $tc_rc

    lake update > "$WORK_DIR/lake_update.log" 2>&1
    lu_rc=$?
    echo "lake update rc=$lu_rc"
    tail -n 20 "$WORK_DIR/lake_update.log"
    [ $lu_rc -eq 0 ] || exit $lu_rc

    lake exe cache get > "$WORK_DIR/cache_get.log" 2>&1
    cg_rc=$?
    echo "lake exe cache get rc=$cg_rc"
    tail -n 20 "$WORK_DIR/cache_get.log"
    [ $cg_rc -eq 0 ] || exit $cg_rc

    lean --version
  )
  SETUP_RC=$?
  log "setup_mathlib_436 rc=$SETUP_RC"
  if [ $SETUP_RC -eq 0 ]; then
    printf 'import Mathlib\nset_option maxHeartbeats 400000\nopen Real Nat Finset BigOperators\ntheorem sdk_smoke_test : (2 : ℕ) + 2 = 4 := by norm_num\n#print axioms sdk_smoke_test\n' \
      | (cd "$MATHLIB_WS" && lake env lean --stdin) > "$RESULTS_DIR/lean436_smoke.txt" 2>&1
    SM_RC=$?
    if [ $SM_RC -eq 0 ] && ! grep -q "error:" "$RESULTS_DIR/lean436_smoke.txt"; then
      LEAN_OK=1
      log "Lean 4.36.0 + Mathlib v4.36.0 smoke test PASSED"
    else
      log "Lean 4.36.0 smoke test FAILED (rc=$SM_RC)"
      head -n 20 "$RESULTS_DIR/lean436_smoke.txt"
    fi
  fi
fi

echo "{\"elan_rc\": $ELAN_RC, \"lean_ok\": $LEAN_OK}" > "$RESULTS_DIR/env_status.json"
df -h / /tmp /dev/shm 2>/dev/null || true

log "=== [4/5] Static Pre-Filter + Isolated Lean 4.36.0 Goedel Verification ==="
cat > "$WORK_DIR/verify_goedel.py" <<'PY'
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
    out = Path("/tmp/goedel.parquet")
    if not out.exists():
        import urllib.request
        url = "https://hf-mirror.com/datasets/Goedel-LM/Lean-workbook-proofs/resolve/main/data/train-00000-of-00001.parquet"
        urllib.request.urlretrieve(url, str(out))
    return str(out)

def split_full_proof(full_proof: str):
    """Extract (thm_name, statement_with_sorry, tactic_body) from Goedel full_proof."""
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
    return True, body

def load_rows():
    import pyarrow.parquet as pq_mod
    pq = find_parquet()
    print("Loading parquet:", pq, flush=True)
    tbl = pq_mod.read_table(pq)
    data = tbl.to_pydict()
    n = tbl.num_rows
    print("Columns:", tbl.column_names, "rows:", n, flush=True)
    pids = data.get("problem_id") or [f"goedel_{i:05d}" for i in range(n)]
    fulls = data.get("full_proof") or data.get("proof") or [""] * n
    rows = []
    for i in range(n):
        thm_name, stmt, proof_body = split_full_proof(fulls[i])
        ok, res = static_check(thm_name, stmt, proof_body)
        rec_id = str(pids[i] or f"goedel_{i:05d}")
        rows.append((rec_id, thm_name, stmt, res if ok else "", ok, "" if ok else res))
    return rows

def verify_one(item, ws: str, timeout_s: int):
    rec_id, thm_name, stmt, body = item
    spliced_body = "\n".join("  " + ln if ln.strip() else "" for ln in body.splitlines())
    spliced = STMT_END.sub(lambda _m: f":= by\n{spliced_body}", stmt, count=1)
    src = f"{HEADER}\n{spliced}\n" + (f"\n#print axioms {thm_name}\n" if thm_name else "")
    t0 = time.time()
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", "--memory=6144", "--stdin"],
            input=src,
            cwd=ws,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return rec_id, False, "timeout", [], time.time() - t0
    except Exception as exc:
        return rec_id, False, f"exc:{type(exc).__name__}", [], time.time() - t0

    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    dt = time.time() - t0
    if proc.returncode != 0:
        err = next((ln.strip()[:200] for ln in out.splitlines() if ": error:" in ln), f"exit_{proc.returncode}")
        return rec_id, False, f"lean_error:{err}", [], dt
    if "declaration uses 'sorry'" in out:
        return rec_id, False, "uses_sorry", [], dt
    axioms = []
    am = AXIOM_LINE.search(out)
    if am:
        axioms = [a.strip() for a in am.group(1).split(",") if a.strip()]
        bad = [a for a in axioms if a not in ALLOWED_AXIOMS]
        if bad:
            return rec_id, False, f"bad_axioms:{','.join(bad)}", axioms, dt
    return rec_id, True, "ok", axioms, dt

def main():
    results_dir = Path(os.environ["RESULTS_DIR"])
    ws = os.environ["MATHLIB_WS"]
    lean_ok = os.environ.get("LEAN_OK", "0") == "1"
    workers = int(os.environ.get("VERIFY_WORKERS", "8"))
    max_verify = int(os.environ.get("MAX_VERIFY", "0"))
    budget_s = float(os.environ.get("BUDGET_HOURS", "3.0")) * 3600.0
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

    if not lean_ok:
        print("Lean 4.36.0 not ready; skipping live verification.", flush=True)
        return

    if max_verify > 0:
        valid_items = valid_items[:max_verify]

    ok_path = results_dir / "goedel_verified_436.jsonl"
    rej_path = results_dir / "goedel_rejected_436.jsonl"
    reasons = Counter()
    n_ok = 0
    n_rej = 0
    deadline = t_start + max(600.0, budget_s - 1200.0)
    print(f"Starting Lean 4.36.0 verification: {len(valid_items)} items, workers={workers}", flush=True)
    with ok_path.open("w", encoding="utf-8") as fok, rej_path.open("w", encoding="utf-8") as frej:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {}
            idx = 0
            while idx < len(valid_items) or futs:
                while idx < len(valid_items) and len(futs) < workers * 2 and time.time() < deadline:
                    it = valid_items[idx]
                    futs[pool.submit(verify_one, it, ws, 90)] = it
                    idx += 1
                if not futs:
                    break
                done = next(as_completed(list(futs.keys())))
                it = futs.pop(done)
                rec_id, ok, reason, axioms, dt = done.result()
                if ok:
                    n_ok += 1
                    reasons["ok"] += 1
                    fok.write(json.dumps({"id": rec_id, "statement": it[2], "reference_proof": it[3], "axioms": axioms, "sec": round(dt, 2)}, ensure_ascii=False) + "\n")
                else:
                    n_rej += 1
                    key = reason.split(":", 1)[0]
                    reasons[key] += 1
                    frej.write(json.dumps({"id": rec_id, "reason": reason, "sec": round(dt, 2)}, ensure_ascii=False) + "\n")
                tot = n_ok + n_rej
                if tot % 100 == 0:
                    fok.flush()
                    frej.flush()
                    print(f"[verify {tot}/{len(valid_items)}] ok={n_ok} rej={n_rej} rate={n_ok/tot:.3f} elapsed={time.time()-t_start:.1f}s", flush=True)

    summary = {
        "total_input": len(rows),
        "static_ok": len(valid_items),
        "verified_attempted": n_ok + n_rej,
        "verified_ok": n_ok,
        "verified_rejected": n_rej,
        "pass_rate_of_attempted": round(n_ok / (n_ok + n_rej), 4) if (n_ok + n_rej) else 0.0,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "reason_counts": dict(reasons.most_common()),
    }
    (results_dir / "verify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VERIFY SUMMARY:", json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
PY

export LEAN_OK
python3 -u "$WORK_DIR/verify_goedel.py"
VERIFY_RC=$?
log "verify_goedel.py rc=$VERIFY_RC"

if [ "$RUN_QWEN_SMOKE" = "1" ]; then
  log "=== [5/5] Qwen/Qwen3.5-4B Download & Transformers-Latest Smoke Check ==="
  python3 -m pip install -q --no-cache-dir --timeout 60 --retries 3 \
    -i https://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com \
    --upgrade "transformers>=5.0.0" > "$WORK_DIR/pip_tf5.log" 2>&1
  log "pip upgrade transformers rc=$?"
  tail -n 10 "$WORK_DIR/pip_tf5.log" 2>/dev/null || true

  python3 -u - <<'PY'
import json, os, time
from pathlib import Path
from huggingface_hub import snapshot_download

results_dir = Path(os.environ["RESULTS_DIR"])
model_id = "Qwen/Qwen3.5-4B"
path = None
for attempt in range(6):
    ep = "https://hf-mirror.com" if attempt % 3 != 2 else "https://huggingface.co"
    os.environ["HF_ENDPOINT"] = ep
    try:
        p = snapshot_download(
            model_id,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py"],
            max_workers=2,
        )
        shards = list(Path(p).glob("*.safetensors"))
        if shards:
            path = p
            print(f"Downloaded {model_id} -> {p} ({len(shards)} shards) via {ep}", flush=True)
            break
    except Exception as exc:
        print(f"HF retry {attempt+1}/6 via {ep}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        time.sleep(5)

info = {"model_id": model_id, "downloaded": bool(path), "path": path}
if path:
    import torch, transformers
    from transformers import AutoTokenizer, AutoConfig
    info["transformers_version"] = transformers.__version__
    try:
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        info["arch"] = getattr(cfg, "architectures", None)
        info["vocab_size"] = len(tok)
        info["cuda"] = torch.cuda.is_available()
    except Exception as exc:
        info["load_error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    print("Qwen3.5-4B smoke info:", json.dumps(info, ensure_ascii=False), flush=True)
(results_dir / "qwen35_4b_smoke.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
PY
fi

log "=== DONE ==="
ls -lh "$RESULTS_DIR"
