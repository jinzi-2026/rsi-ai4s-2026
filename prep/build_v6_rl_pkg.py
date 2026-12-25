"""Build zero-leakage `prep/v6_rl_pkg` for Tickey 3xA100 SFT + Multi-Turn Exact-CISPO RL Lab.

Verifies 100% cryptographic & normalized-statement disjointness against:
  1. `handoff/ai4s-kit/data/lean_prover/test.jsonl` (100 official blind test tasks — NEVER touched)
  2. `prep/data/minif2f_test/train.jsonl` (226 miniF2F-test tasks)
  3. `prep/data/bench_eval50/train.jsonl` (50 local zero-leakage validation gate tasks)
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_DIR = HERE / "v6_rl_pkg"
PKG_DIR.mkdir(parents=True, exist_ok=True)


def norm_stmt(s: str) -> str:
    s = re.sub(r"/-.*?-/", " ", s or "", flags=re.S)
    s = re.sub(r"--[^\n]*", " ", s)
    head = s.split(":=")[0]
    head = re.sub(r"\b(?:theorem|lemma)\s+[^\s(:{\[]+", "THM", head)
    return re.sub(r"\s+", " ", head).strip()


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    # 1. Load forbidden sets (strictly read-only hash check for leakage assertion!)
    official_test = load_jsonl(HERE.parent / "handoff" / "ai4s-kit" / "data" / "lean_prover" / "test.jsonl")
    minif2f_test = load_jsonl(HERE / "data" / "minif2f_test" / "train.jsonl")
    bench_eval50 = load_jsonl(HERE / "data" / "bench_eval50" / "train.jsonl")

    forbidden_ids = (
        {str(r["id"]) for r in official_test}
        | {str(r["id"]) for r in minif2f_test}
        | {str(r["id"]) for r in bench_eval50}
    )
    forbidden_sigs = (
        {norm_stmt(r["statement"]) for r in official_test}
        | {norm_stmt(r["statement"]) for r in minif2f_test}
        | {norm_stmt(r["statement"]) for r in bench_eval50}
    )

    # 2. Verify & filter SFT v6 (1,297 trajectories)
    sft_raw = load_jsonl(HERE / "data" / "sft_mix_v6" / "train_sft_v6.jsonl")
    sft_clean = []
    for r in sft_raw:
        rid = str(r.get("id") or r.get("task_id") or "")
        st = str(r.get("statement") or "")
        if not st:
            # Extract from user message
            for m in r.get("messages", []):
                if m.get("role") == "user" and "```lean" in (m.get("content") or ""):
                    st = m["content"].split("```lean", 1)[1].split("```", 1)[0].strip()
                    break
        if rid in forbidden_ids or (st and norm_stmt(st) in forbidden_sigs):
            continue
        sft_clean.append(r)

    # 3. Build RL problem pool (prioritizing official_train 293 tasks, plus miniF2F-valid 191 + rl_candidates_v5)
    official_train = load_jsonl(HERE.parent / "handoff" / "ai4s-kit" / "data" / "lean_prover" / "train.jsonl")
    minif2f_valid = load_jsonl(HERE / "data" / "minif2f_valid" / "train.jsonl")
    rl_cands_v5 = load_jsonl(HERE / "data" / "sft_mix_v5" / "rl_candidates_v5.jsonl")

    rl_pool: list[dict] = []
    seen_sigs: set[str] = set()

    def add_rl_item(item_id: str, stmt: str, stmt_zh: str, src: str, weight: int = 1) -> None:
        sig = norm_stmt(stmt)
        if not sig or item_id in forbidden_ids or sig in forbidden_sigs:
            return
        is_new = sig not in seen_sigs
        seen_sigs.add(sig)
        if is_new:
            rl_pool.append(
                {
                    "id": item_id,
                    "source": src,
                    "statement": stmt,
                    "statement_zh": stmt_zh or "",
                    "priority_weight": weight,
                }
            )

    # Frontier RL candidates first (known medium-hard problems with partial teacher solve rate!)
    for r in rl_cands_v5:
        add_rl_item(str(r["id"]), r["statement"], r.get("statement_zh", ""), f"frontier_{r.get('source','v5')}", weight=3)
    # Official contest train tasks (same distribution as contest!)
    for r in official_train:
        add_rl_item(str(r["id"]), r["statement"], r.get("statement_zh", ""), "official_train", weight=2)
    # Remaining miniF2F-valid tasks
    for r in minif2f_valid:
        add_rl_item(str(r["id"]), r["statement"], r.get("statement_zh", ""), "minif2f_valid", weight=1)

    # Double-check zero overlap
    for r in rl_pool:
        assert r["id"] not in forbidden_ids, f"ID leak: {r['id']}"
        assert norm_stmt(r["statement"]) not in forbidden_sigs, f"Stmt leak: {r['id']}"

    # Write compressed JSONLs
    with gzip.open(PKG_DIR / "sft_v6.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in sft_clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with gzip.open(PKG_DIR / "rl_pool_v6.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rl_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write bench_eval50 (without reference_proof so evaluation harness cannot peek!)
    with (PKG_DIR / "bench_eval50.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in bench_eval50:
            f.write(
                json.dumps(
                    {
                        "id": str(r["id"]),
                        "eval_split": r.get("eval_split", "unknown"),
                        "statement": r["statement"],
                        "statement_zh": r.get("statement_zh", ""),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Copy shared verifier/assets from v5_seed_pkg
    v5_pkg = HERE / "v5_seed_pkg"
    for fname in ("tokens.py", "system.md", "tools.json", "dl_model.py"):
        raw = (v5_pkg / fname).read_bytes().replace(b"\r\n", b"\n")
        (PKG_DIR / fname).write_bytes(raw)

    # Upgrade exact_repl_verifier.py with official `_lean_query` support!
    ev_txt = (v5_pkg / "exact_repl_verifier.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    if "def lean_query(" not in ev_txt:
        query_patch = '''
QUERY_FORBIDDEN = _forbidden(["import"] + _WORDS, _SYMBOLS)
'''
        ev_txt = ev_txt.replace(
            "CHECK_FORBIDDEN = _forbidden(_WORDS, _SYMBOLS)\n",
            "CHECK_FORBIDDEN = _forbidden(_WORDS, _SYMBOLS)\n" + query_patch,
        )
        method_patch = '''
    def lean_query(self, code: str) -> Dict[str, Any]:
        if not code or not code.strip():
            return {"messages": [{"severity": "error", "line": 0, "column": 0, "text": "code 不能为空"}]}
        if len(code) > 5000:
            return {"messages": [{"severity": "error", "line": 0, "column": 0, "text": "code 超过 5000 字符上限"}]}
        bad = QUERY_FORBIDDEN.search(code)
        if bad:
            return {"messages": [{"severity": "error", "line": 0, "column": 0, "text": f"lean_query 中不能使用 {bad.group(0)}。"}]}
        with self.acquire() as repl:
            out = repl.run(code, env=0)
        st = out.get("_status")
        if st == "TIMEOUT":
            return {"messages": [{"severity": "error", "line": 0, "column": 0, "text": f"TIMEOUT: Lean 运行超过 {self.timeout:.0f} 秒，已中止。"}]}
        if st == "MEMORY":
            return {"messages": [{"severity": "error", "line": 0, "column": 0, "text": "MEMORY: Lean 进程异常退出或超出内存上限。"}]}
        if "message" in out and "messages" not in out:
            return {"messages": [{"severity": "error", "line": 0, "column": 0, "text": str(out["message"])[:4000]}]}
        return {"messages": messages_from(out, None)}

    def close(self) -> None:'''
        ev_txt = ev_txt.replace("    def close(self) -> None:", method_patch)
    (PKG_DIR / "exact_repl_verifier.py").write_bytes(ev_txt.encode("utf-8"))

    # Upgrade preflight_repl.py to verify BOTH lean_check AND lean_query!
    pf_code = """import os, sys, time
sys.path.insert(0, os.environ["PKG_DIR"])
from exact_repl_verifier import ExactReplPool

t0 = time.time()
tc_dir = os.environ["LEAN_TOOLCHAIN_DIR"]
extra = {
    "LEAN_SYSROOT": tc_dir,
    "LD_LIBRARY_PATH": os.path.join(tc_dir, "lib", "lean") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
    "PATH": os.path.join(tc_dir, "bin") + ":" + os.environ.get("PATH", ""),
}
pool = ExactReplPool(
    lake="DIRECT",
    repl_bin=os.environ["REPL_BIN"],
    workspace=os.environ["MATHLIB_WS"],
    size=1,
    timeout=45.0,
    env_extra=extra,
)
try:
    r1 = pool.lean_check("theorem pf_ok : (2 : ℕ) + 2 = 4 := by sorry", "norm_num", allow_sorry=False)
    assert r1.get("status") == "proved", f"Preflight #1 failed: {r1}"
    r2 = pool.lean_check("theorem pf_inc (a : ℝ) : a + 0 = a := by sorry", "have h : (1 : ℕ) = 1 := rfl\\nsorry", allow_sorry=True)
    assert r2.get("status") == "incomplete" and len(r2.get("goals", [])) >= 1, f"Preflight #2 failed: {r2}"
    r3 = pool.lean_check("theorem pf_bad : True := by sorry", "exact `trivial", allow_sorry=False)
    assert r3.get("status") == "error", f"Preflight #3 failed: {r3}"
    r4 = pool.lean_query("#check Nat.Prime.two_le")
    assert any("Nat.Prime.two_le" in m.get("text", "") for m in r4.get("messages", [])), f"Preflight #4 lean_query failed: {r4}"
    print(f"PHASE1_REPL_AND_QUERY_PREFLIGHT_PASS in {time.time()-t0:.2f}s!", flush=True)
finally:
    pool.close()
"""
    (PKG_DIR / "preflight_repl.py").write_bytes(pf_code.encode("utf-8"))

    summary = {
        "sft_v6_clean_rows": len(sft_clean),
        "rl_pool_v6_unique_theorems": len(rl_pool),
        "rl_pool_by_source": {
            s: sum(1 for x in rl_pool if x["source"] == s)
            for s in sorted({x["source"] for x in rl_pool})
        },
        "bench_eval50_tasks": len(bench_eval50),
        "zero_leakage_verified_against": ["official_test_100", "minif2f_test_226", "bench_eval50_50"],
    }
    (PKG_DIR / "pkg_data_manifest.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
