"""Build genuine multi-turn Lean 4.36.0 REPL-verified SFT dataset (sft_mix_v4).

Root cause solved (from bench_train10 diagnostic on sft-v3):
  In direct-only SFT (`lean_check(P) -> proved -> submit(P)`), 100% of post-tool assistant
  turns copied `P` character-for-character, teaching the model to repeat identical broken
  proofs verbatim after `{"status": "error"}`!

Fix:
  1. Holds out `bench_train10` (10 tasks) strictly out-of-sample for zero-leakage validation.
  2. Runs the remaining 293 official `train.jsonl` competition tasks + 350 clean Goedel tasks
     through our real local Lean 4.36.0 + Mathlib v4.36.0 `LeanProverTopic._lean_check` REPL
     to synthesize authentic multi-turn trajectories:
       - `error -> repair -> proved -> submit`: real compiler error line/col/message from a
         perturbed tactic (`linarith`/`ring`/`omega`/`simp`), repaired to the verified proof.
       - `incomplete -> complete -> proved -> submit`: real `sorry` subgoal state (`goals`) from
         replacing the final subproof with `sorry`, completed to the verified proof.
       - `direct -> proved -> submit`: clean 1-shot proof (with `no_loss_on_submit_copy=True`
         supported via `"skip_submit_loss": True` on most rows so the model isn't over-trained
         to verbatim-copy previous tool arguments!).
  3. STRICT DATA ISOLATION: Never touches `test.jsonl` or `miniF2F-test`.
"""

from __future__ import annotations

import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT_DATA = HERE.parent / "handoff" / "ai4s-kit" / "data" / "lean_prover"
SYSTEM_PROMPT = (HERE / "agent_v1" / "prompts" / "system.md").read_text(encoding="utf-8").strip()


def setup_windows_repl_env() -> None:
    if sys.platform != "win32":
        return
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = 9  # type: ignore[attr-defined]
    import rsijudge.topics.lean_prover.lean as _rs_lean
    import rsijudge.topics.lean_prover.repl as _rs_repl

    def _win_kill(p: subprocess.Popen) -> None:
        if p.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    _rs_lean.kill_group = _win_kill
    _rs_repl.kill_group = _win_kill

    tc_bin = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin"
    os.environ["RSIJUDGE_LAKE"] = str(tc_bin / "lake.exe")
    os.environ["RSIJUDGE_LEAN_REPL"] = str(tc_bin / "repl_v436.exe")
    os.environ["RSIJUDGE_LEAN_WORKSPACE"] = str(KIT_DATA / "workspace")
    os.environ["RSIJUDGE_LEAN_REPLS"] = "1"
    os.environ["PATH"] = str(tc_bin) + os.pathsep + os.environ.get("PATH", "")


def format_user_prompt(statement: str, statement_zh: str = "") -> str:
    zh = statement_zh.strip() if statement_zh else "（无中文题面）"
    return f"题目：{zh}\n\nLean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{statement}\n```"


def make_tc(cid: str, name: str, args: dict) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def make_skeleton_variant(proof: str) -> str | None:
    """Replace the tail tactic block or last `have` body with `sorry` to elicit real REPL goals."""
    lines = proof.splitlines()
    if len(lines) < 3:
        return None
    # Replace the last non-empty tactic line (at top-level indent 0 or last indented block) with `sorry`
    for idx in range(len(lines) - 1, 0, -1):
        stripped = lines[idx].strip()
        if stripped and not stripped.startswith("--") and stripped != "sorry":
            indent = lines[idx][: len(lines[idx]) - len(lines[idx].lstrip())]
            cand = "\n".join(lines[:idx] + [indent + "sorry"])
            if cand.strip() != proof.strip():
                return cand
    return None


TACTIC_PERTURBATIONS = [
    (r"\bnlinarith\b(?:\s*\[[^\]]*\])?", "linarith"),
    (r"\blinarith\b(?:\s*\[[^\]]*\])?", "ring"),
    (r"\bfield_simp\b(?:\s*\[[^\]]*\])?", "simp"),
    (r"\bomega\b", "norm_num"),
    (r"\bnorm_num\b(?:\s*\[[^\]]*\])?", "rfl"),
    (r"\bring\b", " rfl"),
    (r"\bring_nf\b", "rfl"),
    (r"\bpositivity\b", "norm_num"),
    (r"\bexact\s+[^\n]+", "simp"),
]


def make_error_variant(proof: str, rng: random.Random) -> str | None:
    """Perturb a closing/intermediate tactic to elicit a real Lean 4.36.0 compiler error."""
    rules = list(TACTIC_PERTURBATIONS)
    rng.shuffle(rules)
    for pat, repl in rules:
        matches = list(re.finditer(pat, proof))
        if matches:
            m = matches[-1]
            cand = proof[: m.start()] + repl + proof[m.end() :]
            if cand.strip() != proof.strip():
                return cand
    # Fallback: truncate last line or replace last line with `exact rfl`
    lines = [ln for ln in proof.splitlines() if ln.strip()]
    if len(lines) >= 2:
        indent = lines[-1][: len(lines[-1]) - len(lines[-1].lstrip())]
        return "\n".join(lines[:-1] + [indent + "rfl"])
    return "rfl"


def build_traj(rec_id: str, source: str, stmt: str, stmt_zh: str, turns: list[tuple[str, dict]], skip_submit_loss: bool) -> dict:
    msgs: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
    ]
    final_proof = turns[-1][0]
    for i, (p_txt, check_out) in enumerate(turns, 1):
        cid = f"call_{rec_id}_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [make_tc(cid, "lean_check", {"proof": p_txt})]})
        msgs.append({"role": "tool", "tool_call_id": cid, "name": "lean_check", "content": json.dumps(check_out, ensure_ascii=False)})
    cid_sub = f"call_{rec_id}_sub"
    sub_out = {"status": "accepted", "proof": final_proof, "message": "证明已记录，本题交互结束。"}
    msgs.append(
        {
            "role": "assistant",
            "content": "",
            "skip_loss": skip_submit_loss,
            "tool_calls": [make_tc(cid_sub, "submit", {"proof": final_proof})],
        }
    )
    msgs.append({"role": "tool", "tool_call_id": cid_sub, "name": "submit", "content": json.dumps(sub_out, ensure_ascii=False)})
    return {"id": rec_id, "source": source, "num_tool_calls": len(turns) + 1, "messages": msgs}


def main() -> int:
    subprocess.run(["taskkill", "/F", "/IM", "repl_v436.exe"], capture_output=True)
    subprocess.run(["taskkill", "/F", "/IM", "lake.exe"], capture_output=True)
    setup_windows_repl_env()

    rng = random.Random(42)
    out_dir = HERE / "data" / "sft_mix_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    holdout_path = HERE / "data" / "bench_train10" / "train.jsonl"
    holdout_ids = {json.loads(ln)["id"] for ln in holdout_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    print(f"Excluding {len(holdout_ids)} held-out validation IDs: {sorted(holdout_ids)}", flush=True)

    official_all = [json.loads(ln) for ln in (KIT_DATA / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    official_train = [r for r in official_all if r["id"] not in holdout_ids]
    print(f"Official train rows after holdout exclusion: {len(official_train)}", flush=True)

    # Also grab 250 short/medium Goedel rows from sft_mix_v2
    v2_rows = [json.loads(ln) for ln in (HERE / "data" / "sft_mix_v2" / "train_mix_1200.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    goedel_candidates = []
    for r in v2_rows:
        if r.get("source") == "goedel_dedent_436norm":
            # Extract statement & proof from user/assistant messages
            u = r["messages"][1]["content"]
            m_st = re.search(r"```lean\n(.*?)\n```", u, re.S)
            tc0 = json.loads(r["messages"][2]["tool_calls"][0]["function"]["arguments"])
            if m_st and tc0.get("proof") and len(tc0["proof"]) <= 1400:
                goedel_candidates.append({"id": r["id"], "statement": m_st.group(1), "statement_zh": "", "reference_proof": tc0["proof"]})
    rng.shuffle(goedel_candidates)
    goedel_sub = goedel_candidates[:200]

    from rsijudge.topics.lean_prover.topic import LeanProverTopic

    topic = LeanProverTopic(data_dir=KIT_DATA)
    trajs: list[dict] = []
    counts = {"official_direct": 0, "official_error_repair": 0, "official_skel_complete": 0, "goedel_error_repair": 0, "goedel_direct": 0, "gold_unproved_skipped": 0}
    t0 = time.time()
    try:
        for idx, row in enumerate(official_train, 1):
            stmt = row["statement"]
            zh = row.get("statement_zh", "") or ""
            gold = row["reference_proof"]
            gold_out = topic._lean_check({"statement": stmt}, gold)
            if gold_out.get("status") != "proved":
                counts["gold_unproved_skipped"] += 1
                continue

            # 1) Always emit an error->repair->proved trajectory (teaches modifying broken proofs!)
            err_cand = make_error_variant(gold, rng)
            if err_cand:
                err_out = topic._lean_check({"statement": stmt}, err_cand)
                if err_out.get("status") == "error":
                    # Only keep submit loss on 25% of rows so copy-bias never dominates!
                    trajs.append(build_traj(f"{row['id']}_rep", "official_error_repair", stmt, zh, [(err_cand, err_out), (gold, gold_out)], skip_submit_loss=(rng.random() < 0.75)))
                    counts["official_error_repair"] += 1

            # 2) Emit skeleton->complete->proved on ~50% of multi-line proofs
            skel_cand = make_skeleton_variant(gold)
            if skel_cand and rng.random() < 0.55:
                skel_out = topic._lean_check({"statement": stmt}, skel_cand)
                if skel_out.get("status") == "incomplete" and skel_out.get("goals"):
                    trajs.append(build_traj(f"{row['id']}_skel", "official_skel_complete", stmt, zh, [(skel_cand, skel_out), (gold, gold_out)], skip_submit_loss=(rng.random() < 0.75)))
                    counts["official_skel_complete"] += 1

            # 3) Emit direct 1-shot proof (with submit copy-loss masked on 75% of rows)
            trajs.append(build_traj(f"{row['id']}_dir", "official_direct", stmt, zh, [(gold, gold_out)], skip_submit_loss=(rng.random() < 0.75)))
            counts["official_direct"] += 1

            if idx % 30 == 0:
                print(f"[official {idx}/{len(official_train)}] elapsed={time.time()-t0:.1f}s counts={counts}", flush=True)

        for idx, row in enumerate(goedel_sub, 1):
            stmt = row["statement"]
            gold = row["reference_proof"]
            gold_out = topic._lean_check({"statement": stmt}, gold)
            if gold_out.get("status") != "proved":
                counts["gold_unproved_skipped"] += 1
                continue
            err_cand = make_error_variant(gold, rng)
            if err_cand and rng.random() < 0.7:
                err_out = topic._lean_check({"statement": stmt}, err_cand)
                if err_out.get("status") == "error":
                    trajs.append(build_traj(f"g_{row['id']}_rep", "goedel_error_repair", stmt, "", [(err_cand, err_out), (gold, gold_out)], skip_submit_loss=True))
                    counts["goedel_error_repair"] += 1
                    continue
            trajs.append(build_traj(f"g_{row['id']}_dir", "goedel_direct", stmt, "", [(gold, gold_out)], skip_submit_loss=True))
            counts["goedel_direct"] += 1
            if idx % 50 == 0:
                print(f"[goedel {idx}/{len(goedel_sub)}] elapsed={time.time()-t0:.1f}s counts={counts}", flush=True)
    finally:
        topic.close()

    rng.shuffle(trajs)
    out_file = out_dir / "train_multiturn_v4.jsonl"
    with out_file.open("w", encoding="utf-8", newline="\n") as f:
        for t in trajs:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    manifest = {"total_trajectories": len(trajs), "counts": counts, "excluded_holdout_ids": sorted(holdout_ids), "elapsed_seconds": round(time.time() - t0, 1)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE:", json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
