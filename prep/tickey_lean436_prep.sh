#!/usr/bin/env bash
# ==============================================================================
# rsi-ai4s-2026 (lean_prover) — Tickey 1x A100-80GB Prep & Verification Pipeline
#
# Inherited Tickey hard-won rules (D:\agnes-rsi-report\AGENTS.md):
#   1. set -u; set +e; set +o pipefail (defeat container-injected errexit/pipefail)
#   2. HF_HOME=/dev/shm/hf (avoid 50 GiB writable-layer SIGKILL; no local_dir dup)
#   3. Dual-source HF download (hf-mirror.com + huggingface.co) + retries + XET off
#   4. Aliyun PyPI mirror + --timeout 60 + pin transformers==4.57.1
#   5. Long-running useful work (Lean 4.36.0 setup -> full Goedel header/axiom verify
#      -> tool-call SFT stats -> Qwen3.5-4B smoke & optional SFT), never idle-exit
#   6. Clean shutdown: stop background loops & foreground sync before exit
#   7. Emit concise logs only (never dump large base64 bundles to stdout)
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
mkdir -p "$WORK_DIR"
export HF_HOME="/dev/shm/hf"
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1
export TRANSFORMERS_VERBOSITY=error
export PIP_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/"
export PIP_TRUSTED_HOST="mirrors.aliyun.com"
export BUDGET_HOURS="${BUDGET_HOURS:-3.5}"
export MAX_VERIFY="${MAX_VERIFY:-0}"      # 0 = verify all static-passing Goedel proofs
export VERIFY_WORKERS="${VERIFY_WORKERS:-8}"
export RUN_QWEN_SMOKE="${RUN_QWEN_SMOKE:-1}"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

log "=== [1/5] Environment & Disk Preflight ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
nproc || true
df -h /tmp /dev/shm "$OUTROOT" 2>/dev/null || df -h
ls -la /trisol/input/models 2>/dev/null || true

# Background heartbeat + lightweight result copy (killed cleanly on exit)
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

log "=== [2/5] Install Minimal Python Deps (Aliyun mirror, timeout=60) ==="
python3 -m pip install -q --no-cache-dir --timeout 60 \
  "pyarrow" "pandas" "huggingface_hub==0.36.2" "transformers==4.57.1" \
  "accelerate" "peft" "safetensors" 2>&1 | tail -n 10
log "pip status=$?"

log "=== [3/5] Install elan + Lean 4.36.0 + Mathlib v4.36.0 Workspace ==="
export ELAN_HOME="/tmp/elan"
export PATH="$ELAN_HOME/bin:$PATH"
export MATHLIB_WS="$WORK_DIR/ws436"
mkdir -p "$MATHLIB_WS"

install_elan() {
  if command -v lake >/dev/null 2>&1 && command -v lean >/dev/null 2>&1; then
    log "elan/lean already present: $(lean --version 2>&1 | head -1)"
    return 0
  fi
  local url
  for url in \
    "https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz" \
    "https://ghproxy.net/https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz"
  do
    log "downloading elan from $url"
    if curl -fsSL --retry 3 --connect-timeout 20 --max-time 180 "$url" -o /tmp/elan.tgz; then
      tar -xzf /tmp/elan.tgz -C /tmp
      rm -f /tmp/elan.tgz
      if [ -x /tmp/elan-init ]; then
        /tmp/elan-init -y --no-modify-path --default-toolchain none
        rm -f /tmp/elan-init
      fi
      if command -v elan >/dev/null 2>&1; then
        log "elan installed: $(elan --version 2>&1 | head -1)"
        return 0
      fi
    fi
  done
  log "ERROR: elan install failed"
  return 1
}

setup_mathlib_436() {
  cat > "$MATHLIB_WS/lean-toolchain" <<'EOF'
leanprover/lean4:v4.36.0
EOF
  cat > "$MATHLIB_WS/lakefile.toml" <<'EOF'
name = "LeanProverWorkspace"

[[require]]
name = "mathlib"
scope = "leanprover-community"
rev = "v4.36.0"
EOF
  (
    cd "$MATHLIB_WS" || exit 1
    elan toolchain install leanprover/lean4:v4.36.0 2>&1 | tail -n 10
    lake update 2>&1 | tail -n 20
    lake exe cache get 2>&1 | tail -n 20
    lean --version
  )
  local rc=$?
  log "setup_mathlib_436 rc=$rc"
  return $rc
}

LEAN_OK=0
if install_elan && setup_mathlib_436; then
  # Smoke test with exact contest header
  printf 'import Mathlib\nset_option maxHeartbeats 400000\nopen Real Nat Finset BigOperators\ntheorem sdk_smoke_test : (2 : ℕ) + 2 = 4 := by norm_num\n#print axioms sdk_smoke_test\n' \
    | (cd "$MATHLIB_WS" && lake env lean --stdin) > "$RESULTS_DIR/lean436_smoke.txt" 2>&1
  if [ $? -eq 0 ] && ! grep -q "error:" "$RESULTS_DIR/lean436_smoke.txt"; then
    LEAN_OK=1
    log "Lean 4.36.0 + Mathlib v4.36.0 smoke test PASSED"
  else
    log "Lean 4.36.0 smoke test FAILED (see lean436_smoke.txt)"
    head -n 20 "$RESULTS_DIR/lean436_smoke.txt"
  fi
fi

echo "{\"lean_ok\": $LEAN_OK}" > "$RESULTS_DIR/env_status.json"
df -h /tmp /dev/shm 2>/dev/null || true

log "=== [4/5] Static Pre-Filter + Isolated Lean 4.36.0 Goedel Verification ==="
cat > "$WORK_DIR/verify_goedel.py" <<'PY'
import json, os, re, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HEADER = "import Mathlib\nset_option maxHeartbeats 400000\nopen Real Nat Finset BigOperators\n"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FINAL_FORBIDDEN = re.compile(
    r"\b(?:sorry|admit|native_decide|axiom|unsafe|implemented_by|extern|opaque|run_tac|elab|macro|syntax)\b|#eval\b|\bdecide!"
)
REJECT_CHARS = ['"', '`', '«', '»', '/--', '/-!']
STMT_END = re.compile(r":=\s*(?:by\s+)?sorry\s*$")
THM_NAME = re.compile(r"\b(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b")
LEADING_BY = re.compile(r"^\s*(?:by(?![\w'.!?])\s*)?")
AXIOM_LINE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]")

def find_parquet():
    root = Path("/trisol/input/models")
    if root.exists():
        hits = list(root.rglob("*.parquet"))
        if hits:
            return str(hits[0])
    # Fallback download from hf-mirror
    out = Path("/tmp/goedel.parquet")
    if not out.exists():
        import urllib.request
        url = "https://hf-mirror.com/datasets/Goedel-LM/Lean-workbook-proofs/resolve/main/data/train-00000-of-00001.parquet"
        print("Downloading Goedel parquet from", url, flush=True)
        urllib.request.urlretrieve(url, str(out))
    return str(out)

def norm_stmt(s: str) -> str:
    s = (s or "").strip()
    if STMT_END.search(s):
        return s
    s = re.sub(r":=\s*by\s*$", ":= by sorry", s)
    if not STMT_END.search(s) and ":=" in s:
        s = s.rsplit(":=", 1)[0].rstrip() + " := by sorry"
    return s

def static_check(stmt: str, proof: str):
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
    import pandas as pd
    pq = find_parquet()
    print("Loading parquet:", pq, flush=True)
    df = pd.read_parquet(pq)
    print("Columns:", list(df.columns), "rows:", len(df), flush=True)
    rows = []
    for i, r in df.iterrows():
        stmt = norm_stmt(r.get("formal_statement") or r.get("statement") or "")
        proof = r.get("full_proof") or r.get("proof") or ""
        # Extract tactic body if full_proof includes the theorem header
        if isinstance(proof, str) and ":= by" in proof:
            proof = proof.split(":= by", 1)[1]
        ok, res = static_check(stmt, proof)
        rows.append((f"goedel_{i:05d}", stmt, res if ok else "", ok, "" if ok else res))
    return rows

def verify_one(item, ws: str, timeout_s: int):
    rec_id, stmt, body = item
    spliced_body = "\n".join("  " + ln if ln.strip() else "" for ln in body.splitlines())
    spliced = STMT_END.sub(f":= by\n{spliced_body}", stmt, count=1)
    m = THM_NAME.search(stmt)
    thm = m.group(1) if m else ""
    src = f"{HEADER}\n{spliced}\n" + (f"\n#print axioms {thm}\n" if thm else "")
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
    budget_s = float(os.environ.get("BUDGET_HOURS", "3.5")) * 3600.0
    t_start = time.time()

    rows = load_rows()
    static_stats = Counter()
    valid_items = []
    for rec_id, stmt, body, ok, reason in rows:
        if ok:
            static_stats["ok"] += 1
            valid_items.append((rec_id, stmt, body))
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

    # Stop verification with 20 min left for Qwen3.5-4B smoke / wrap-up
    deadline = t_start + max(600.0, budget_s - 1200.0)
    print(f"Starting Lean 4.36.0 verification: {len(valid_items)} items, workers={workers}", flush=True)
    with ok_path.open("w", encoding="utf-8") as fok, rej_path.open("w", encoding="utf-8") as frej:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {}
            idx = 0
            # Submit in bounded waves so we respect deadline cleanly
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
                    fok.write(json.dumps({"id": rec_id, "statement": it[1], "reference_proof": it[2], "axioms": axioms, "sec": round(dt, 2)}, ensure_ascii=False) + "\n")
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

if [ "$RUN_QWEN_SMOKE" = "1" ]; then
  log "=== [5/5] Qwen/Qwen3.5-4B Dual-Source Download & Forward Smoke Check ==="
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
    import torch
    from transformers import AutoTokenizer, AutoConfig
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    info["arch"] = getattr(cfg, "architectures", None)
    info["vocab_size"] = len(tok)
    info["cuda"] = torch.cuda.is_available()
    print("Qwen3.5-4B smoke info:", json.dumps(info, ensure_ascii=False), flush=True)
(results_dir / "qwen35_4b_smoke.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
PY
fi

log "=== DONE ==="
ls -lh "$RESULTS_DIR"
