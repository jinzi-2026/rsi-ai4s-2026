"""Verify proof JSONL records against the exact rsi-ai4s-2026 lean_prover rules.

Modes:
  1. --static-only (fast, works anywhere without Lean):
     Applies the official static verifier checks from rsijudge.topics.lean_prover.lean
     (statement ending, forbidden keywords, rejected chars like doc comments/backticks).
  2. Full Lean mode (default, for Tickey / any node with Lean 4.36.0 + Mathlib v4.36.0):
     Runs each candidate proof in an ISOLATED `lean` subprocess with the exact contest header
     and `#print axioms`, checks exit code, errors, sorry, and allowed axioms.
     Supports multiprocessing (--workers) and checkpoint resume (--resume).

Usage (local static pre-filter on laptop):
  D:\\miniconda3\\python.exe -X utf8 verify_goedel_header.py `
      --input data/goedel_sft/train.jsonl `
      --out-dir data/goedel_static_checked `
      --static-only

Usage (full Lean 4.36.0 verification on Tickey):
  python3 -X utf8 verify_goedel_header.py `
      --input data/goedel_sft/train.jsonl `
      --out-dir data/goedel_verified_436 `
      --workers 16 --timeout 120 --resume
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rsijudge.topics.lean_prover import lean as L

THEOREM_NAME_RE = re.compile(r"\b(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b")
LEADING_BY_RE = re.compile(r"^\s*(?:by(?![\w'.!?])\s*)?")
COMMENT_LINE_RE = re.compile(r"^\s*--")


def strip_leading_by(proof: str) -> str:
    """Match official convention: proof is the tactic block AFTER `:= by`."""
    p = proof.strip("\r\n")
    return LEADING_BY_RE.sub("", p, count=1).rstrip()


def strip_line_comments_for_check(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not COMMENT_LINE_RE.match(line))


def static_check(statement: str, proof: str) -> tuple[bool, str]:
    """Run fast static checks aligned with rsijudge.topics.lean_prover.lean."""
    if not statement or not L._STATEMENT_END.search(statement):
        return False, "bad_statement_end"
    body = strip_leading_by(proof)
    if not body.strip():
        return False, "empty_proof"
    if len(body) > 20_000:
        return False, "proof_too_long"

    # Official verifier checks forbidden keywords/chars on the proof text
    if L.FINAL_FORBIDDEN.search(body):
        m = L.FINAL_FORBIDDEN.search(body)
        return False, f"forbidden_keyword:{m.group(0)}"

    # Check rejected chars (note: official rejects '"', '`', '«', '»', '/--', '/-!')
    for ch, _label in L._REJECT_CHARS:
        if ch in body:
            return False, f"rejected_char:{ch}"

    # Optional: warn/check if proof uses open-only namespaces not in official header
    return True, "ok"


def build_lean_source(statement: str, proof: str) -> tuple[str, str]:
    """Splice proof back into statement using the exact contest HEADER + #print axioms.
    Preserves original relative indentation (avoid stripping line 1 and re-indenting)."""
    raw_body = (proof or "").rstrip()
    if raw_body and not raw_body.startswith("\n"):
        raw_body = "\n" + raw_body
    spliced = L._STATEMENT_END.sub(lambda _m: ":= by" + raw_body, statement, count=1)

    m = THEOREM_NAME_RE.search(statement)
    thm_name = m.group(1) if m else ""
    src = f"{L.HEADER}\n{spliced}\n"
    if thm_name:
        src += f"\n#print axioms {thm_name}\n"
    return src, thm_name


def verify_one_lean(args_tuple: tuple[dict, int, int, str | None]) -> tuple[str, dict, bool, str, list[str], float]:
    row, timeout_s, memory_mb, lean_bin = args_tuple
    rec_id = str(row.get("id", ""))
    stmt = row.get("statement", "")
    proof = row.get("reference_proof", "")
    t0 = time.time()

    ok, reason = static_check(stmt, proof)
    if not ok:
        return rec_id, row, False, f"static:{reason}", [], time.time() - t0

    src, thm_name = build_lean_source(stmt, proof)
    cmd = [lean_bin or "lean", f"--memory={memory_mb}", "--stdin"]

    try:
        proc = subprocess.run(
            cmd,
            input=src,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return rec_id, row, False, "lean_timeout", [], time.time() - t0
    except FileNotFoundError:
        return rec_id, row, False, "lean_not_found", [], time.time() - t0

    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    elapsed = time.time() - t0

    if proc.returncode != 0:
        first_err = ""
        for line in out.splitlines():
            if ": error:" in line:
                first_err = line.strip()[:240]
                break
        return rec_id, row, False, f"lean_error:{first_err or f'exit_{proc.returncode}'}", [], elapsed

    axioms: list[str] = []
    if thm_name:
        axioms = L.parse_axioms(out, thm_name)
        bad = L.bad_axioms(axioms)
        if bad:
            return rec_id, row, False, f"bad_axioms:{','.join(bad)}", axioms, elapsed

    if "declaration uses 'sorry'" in out:
        return rec_id, row, False, "uses_sorry", axioms, elapsed

    return rec_id, row, True, "ok", axioms, elapsed


def load_done_ids(paths: list[Path]) -> set[str]:
    done: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(str(json.loads(line)["id"]))
                except Exception:
                    continue
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify proofs under official lean_prover rules")
    ap.add_argument("--input", required=True, help="Input JSONL with id/statement/reference_proof")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--static-only", action="store_true", help="Only run static rule checks (no Lean needed)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel Lean worker processes")
    ap.add_argument("--timeout", type=int, default=120, help="Per-proof Lean timeout in seconds")
    ap.add_argument("--memory-mb", type=int, default=L.MEMORY_MB, help="Lean --memory limit in MB")
    ap.add_argument("--lean-bin", default=None, help="Path to lean executable (default: lean in PATH)")
    ap.add_argument("--limit", type=int, default=0, help="Only check first N records (0 = all)")
    ap.add_argument("--resume", action="store_true", help="Skip IDs already in verified.jsonl / rejected.jsonl")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok_path = out_dir / "verified.jsonl"
    rej_path = out_dir / "rejected.jsonl"
    stats_path = out_dir / "stats.json"

    rows: list[dict] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break

    done_ids = load_done_ids([ok_path, rej_path]) if args.resume else set()
    pending = [r for r in rows if str(r.get("id", "")) not in done_ids]

    print(f"Input: {len(rows)} rows, skipped(resume): {len(done_ids)}, pending: {len(pending)}")
    reasons = Counter()
    n_ok = 0
    n_rej = 0
    t_start = time.time()

    mode = "a" if args.resume else "w"
    with ok_path.open(mode, encoding="utf-8") as f_ok, rej_path.open(mode, encoding="utf-8") as f_rej:
        if args.static_only:
            for r in pending:
                ok, reason = static_check(r.get("statement", ""), r.get("reference_proof", ""))
                if ok:
                    r_out = dict(r)
                    r_out["reference_proof"] = strip_leading_by(r["reference_proof"])
                    r_out["static_check"] = "ok"
                    f_ok.write(json.dumps(r_out, ensure_ascii=False) + "\n")
                    n_ok += 1
                    reasons["ok"] += 1
                else:
                    f_rej.write(json.dumps({"id": r.get("id"), "reason": reason}, ensure_ascii=False) + "\n")
                    n_rej += 1
                    reasons[reason.split(":", 1)[0] if reason.startswith("lean_error") else reason] += 1
        else:
            tasks = [(r, args.timeout, args.memory_mb, args.lean_bin) for r in pending]
            with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = [pool.submit(verify_one_lean, t) for t in tasks]
                for i, fut in enumerate(as_completed(futs), 1):
                    rec_id, r, ok, reason, axioms, elapsed = fut.result()
                    if ok:
                        r_out = dict(r)
                        r_out["reference_proof"] = strip_leading_by(r["reference_proof"])
                        r_out["verified_lean"] = L.LEAN_VERSION
                        r_out["axioms"] = axioms
                        r_out["verify_seconds"] = round(elapsed, 2)
                        f_ok.write(json.dumps(r_out, ensure_ascii=False) + "\n")
                        f_ok.flush()
                        n_ok += 1
                        reasons["ok"] += 1
                    else:
                        f_rej.write(json.dumps({"id": rec_id, "reason": reason, "verify_seconds": round(elapsed, 2)}, ensure_ascii=False) + "\n")
                        f_rej.flush()
                        n_rej += 1
                        key = reason.split(":", 1)[0] if ":" in reason else reason
                        reasons[key] += 1
                    if i % 50 == 0 or i == len(futs):
                        print(f"[{i}/{len(futs)}] ok={n_ok} rej={n_rej} elapsed={time.time()-t_start:.1f}s")

    total = n_ok + n_rej
    stats = {
        "input": str(in_path),
        "mode": "static_only" if args.static_only else f"lean_{L.LEAN_VERSION}",
        "header": L.HEADER,
        "processed_this_run": total,
        "ok": n_ok,
        "rejected": n_rej,
        "pass_rate": round(n_ok / total, 4) if total else 0.0,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "reason_counts": dict(reasons.most_common()),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
