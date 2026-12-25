"""Verify Hard-Mathlib Goedel candidates (`hard_goedel_candidates_v9.jsonl.gz`) against Lean 4.36.0 + Mathlib v4.36.0.

Zero fabricated outputs: every direct proof, `have ... := by sorry` skeleton, and
reverse-curriculum Tier 1/2 state is verified by a real Direct-REPL worker.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from collections import Counter
from typing import Any

from exact_repl_verifier import ExactReplPool
from v7_synth_official import find_have_by_blocks, format_user_prompt


def _make_direct_sft_record(row: dict[str, Any], system_prompt: str, proof_body: str, check_out: dict[str, Any]) -> dict[str, Any]:
    stmt = row["statement"]
    stmt_zh = row.get("statement_zh", "")
    tc_check = {
        "id": "call_check_1",
        "type": "function",
        "function": {"name": "lean_check", "arguments": json.dumps({"proof": proof_body}, ensure_ascii=False)},
    }
    tc_submit = {
        "id": "call_submit_1",
        "type": "function",
        "function": {"name": "submit", "arguments": json.dumps({"proof": proof_body}, ensure_ascii=False)},
    }
    clean_check_obs = {
        "status": "proved",
        "goals": [],
        "messages": check_out.get("messages", []),
    }
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
        {"role": "assistant", "content": "", "tool_calls": [tc_check]},
        {"role": "tool", "tool_call_id": "call_check_1", "name": "lean_check", "content": json.dumps(clean_check_obs, ensure_ascii=False)},
        {"role": "assistant", "content": "", "tool_calls": [tc_submit]},
        {"role": "tool", "tool_call_id": "call_submit_1", "name": "submit", "content": json.dumps({"status": "submitted"}, ensure_ascii=False)},
    ]
    return {
        "id": f"v9_hg_{row['id']}",
        "source": "v9_hard_goedel_direct",
        "tags": row.get("tags", []),
        "statement": stmt,
        "num_turns": 2,
        "messages": msgs,
    }


def _make_subgoal_sft_record(
    row: dict[str, Any],
    system_prompt: str,
    skel_proof: str,
    skel_obs: dict[str, Any],
    full_proof: str,
) -> dict[str, Any]:
    stmt = row["statement"]
    stmt_zh = row.get("statement_zh", "")
    tc_skel = {
        "id": "call_check_1",
        "type": "function",
        "function": {"name": "lean_check", "arguments": json.dumps({"proof": skel_proof}, ensure_ascii=False)},
    }
    tc_full = {
        "id": "call_check_2",
        "type": "function",
        "function": {"name": "lean_check", "arguments": json.dumps({"proof": full_proof}, ensure_ascii=False)},
    }
    tc_submit = {
        "id": "call_submit_1",
        "type": "function",
        "function": {"name": "submit", "arguments": json.dumps({"proof": full_proof}, ensure_ascii=False)},
    }
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
        {"role": "assistant", "content": "", "tool_calls": [tc_skel]},
        {"role": "tool", "tool_call_id": "call_check_1", "name": "lean_check", "content": json.dumps(skel_obs, ensure_ascii=False)},
        {"role": "assistant", "content": "", "tool_calls": [tc_full]},
        {"role": "tool", "tool_call_id": "call_check_2", "name": "lean_check", "content": json.dumps({"status": "proved", "goals": [], "messages": []}, ensure_ascii=False)},
        {"role": "assistant", "content": "", "tool_calls": [tc_submit]},
        {"role": "tool", "tool_call_id": "call_submit_1", "name": "submit", "content": json.dumps({"status": "submitted"}, ensure_ascii=False)},
    ]
    return {
        "id": f"v9_hg_sub_{row['id']}",
        "source": "v9_hard_goedel_have_sorry",
        "tags": row.get("tags", []),
        "statement": stmt,
        "num_turns": 3,
        "messages": msgs,
    }


def _strip_by_prefix(pf: str) -> str:
    s = (pf or "").strip()
    if s.startswith(":= by"):
        s = s[5:].strip()
    elif s.startswith("by "):
        s = s[3:].strip()
    elif s.startswith("by\n"):
        s = s[3:].strip()
    return s


def _build_skeleton(proof: str, blocks: list[tuple[int, int, str]], indices: list[int]) -> str:
    lines = proof.splitlines()
    rep_map = {blocks[idx][0]: (blocks[idx][1], blocks[idx][2]) for idx in indices}
    out = []
    i = 0
    while i < len(lines):
        if i in rep_map:
            end_i, rep = rep_map[i]
            out.append(rep)
            i = end_i
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def verify_and_build_v9_hard_goedel(
    candidates: list[dict[str, Any]],
    system_prompt: str,
    forbidden_ids: set[str],
    tc_dir: str,
    repl_bin: str,
    mathlib_ws: str,
    pool_size: int = 12,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    t0 = time.time()
    extra = {
        "LEAN_SYSROOT": tc_dir,
        "LD_LIBRARY_PATH": os.path.join(tc_dir, "lib", "lean") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
        "PATH": os.path.join(tc_dir, "bin") + ":" + os.environ.get("PATH", ""),
    }
    pool = ExactReplPool(
        lake="DIRECT",
        repl_bin=repl_bin,
        workspace=mathlib_ws,
        size=pool_size,
        timeout=timeout_s,
        env_extra=extra,
    )

    direct_sft: list[dict[str, Any]] = []
    subgoal_sft: list[dict[str, Any]] = []
    curriculum_states: list[dict[str, Any]] = []
    tag_verified = Counter()
    tag_attempted = Counter()
    fail_reasons = Counter()

    def _work(row: dict[str, Any]) -> dict[str, Any]:
        rid = str(row.get("id", ""))
        if rid in forbidden_ids:
            return {"ok": False, "reason": "forbidden_id", "row": row}
        stmt = (row.get("statement") or "").strip()
        pf = _strip_by_prefix(row.get("reference_proof") or "")
        if not stmt or not pf:
            return {"ok": False, "reason": "empty", "row": row}
        try:
            res = pool.lean_check(stmt, pf, allow_sorry=False)
        except Exception as e:
            return {"ok": False, "reason": f"exc:{type(e).__name__}", "row": row}
        status = str(res.get("status") or "")
        if status != "proved":
            return {"ok": False, "reason": status or "not_proved", "row": row}

        out: dict[str, Any] = {
            "ok": True,
            "row": row,
            "direct": _make_direct_sft_record(row, system_prompt, pf, res),
            "subgoal": None,
            "cur": None,
        }
        # Build real-REPL verified `have ... := by sorry` skeleton for multi-step proofs
        blocks = find_have_by_blocks(pf)
        if blocks:
            pick_idxs = [len(blocks) - 1]
            if len(blocks) >= 2:
                pick_idxs = [len(blocks) - 2, len(blocks) - 1]
            skel = _build_skeleton(pf, blocks, pick_idxs)
            try:
                sk_res = pool.lean_check(stmt, skel, allow_sorry=True)
                sk_status = str(sk_res.get("status") or "")
                sk_goals = sk_res.get("goals") or []
                sk_msgs = sk_res.get("messages") or []
                sk_errs = [m for m in sk_msgs if m.get("severity") == "error"]
                if sk_status == "incomplete" and sk_goals and not sk_errs:
                    clean_sk = {"status": "incomplete", "goals": sk_goals[:4], "messages": sk_msgs[:4]}
                    out["subgoal"] = _make_subgoal_sft_record(row, system_prompt, skel, clean_sk, pf)
                    tier = 1 if len(pick_idxs) == 1 else 2
                    tc_skel = {
                        "id": "call_check_1",
                        "type": "function",
                        "function": {"name": "lean_check", "arguments": json.dumps({"proof": skel}, ensure_ascii=False)},
                    }
                    out["cur"] = {
                        "id": f"v9_hg_cur_t{tier}_{rid}",
                        "source": f"v9_hard_goedel_cur_tier{tier}",
                        "tier": tier,
                        "statement": stmt,
                        "statement_zh": row.get("statement_zh", ""),
                        "prefix_messages": [
                            {"role": "assistant", "content": "", "tool_calls": [tc_skel]},
                            {"role": "tool", "tool_call_id": "call_check_1", "name": "lean_check", "content": json.dumps(clean_sk, ensure_ascii=False)},
                        ],
                    }
            except Exception:
                pass
        return out

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_size) as ex:
            futs = [ex.submit(_work, r) for r in candidates]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                done += 1
                res = fut.result()
                row = res["row"]
                tags = row.get("tags", [])
                for t in tags:
                    tag_attempted[t] += 1
                if res["ok"]:
                    direct_sft.append(res["direct"])
                    for t in tags:
                        tag_verified[t] += 1
                    if res["subgoal"] is not None:
                        subgoal_sft.append(res["subgoal"])
                    if res["cur"] is not None:
                        curriculum_states.append(res["cur"])
                else:
                    fail_reasons[res["reason"]] += 1
                if done % 200 == 0 or done == len(candidates):
                    print(
                        f"[V9-VERIFY] {done}/{len(candidates)} | proved={len(direct_sft)} "
                        f"subgoal={len(subgoal_sft)} cur={len(curriculum_states)} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
    finally:
        try:
            pool.close()
        except Exception:
            pass

    stats = {
        "attempted": len(candidates),
        "verified_direct": len(direct_sft),
        "verified_subgoal_sorry": len(subgoal_sft),
        "verified_curriculum": len(curriculum_states),
        "verify_rate_pct": round(len(direct_sft) / max(1, len(candidates)) * 100, 1),
        "elapsed_s": round(time.time() - t0, 1),
        "top_fail_reasons": dict(fail_reasons.most_common(10)),
        "tag_verified": dict(tag_verified.most_common()),
        "tag_attempted": dict(tag_attempted.most_common()),
    }
    return {
        "direct_sft": direct_sft,
        "subgoal_sft": subgoal_sft,
        "curriculum_states": curriculum_states,
        "stats": stats,
    }
