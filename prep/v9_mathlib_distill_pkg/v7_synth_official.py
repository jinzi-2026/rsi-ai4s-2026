"""Startup Real-REPL Multi-Turn `lean_query` + Indentation-Aware `have ... sorry` + Reverse-Curriculum Generator (v7.0).

Runs inside Tickey `4xA100` on Linux in ~60-90 seconds using a 12-process Direct-REPL pool over ONLY the
`293` held-in `official_train` problems (`held_in_official_293.jsonl.gz` — 100% disjoint from `test.jsonl`,
`miniF2F-test`, and `bench_eval50`).

Produces three 100% real-REPL-verified datasets (zero fabricated tool outputs, zero foreign `<think>`):
  1. `lean_query_trajs`:
     - Pattern 1A (2-turn): `lean_query("#check ...")` -> real Mathlib v4.36 signature -> `lean_check(ref)` -> `proved`
     - Pattern 1B (3-turn): realistic `unknown identifier` mutation -> real `lean_check` error ->
       `lean_query("#check <true_id>")` -> real signature -> `lean_check(ref)` -> `proved`
  2. `subgoal_sorry_trajs`:
     - Indentation-aware parser for BOTH single-line (`have h : T := by tac`) and multi-line
       (`have h : T := by\n    ...`) blocks at ANY indentation level (`{ ... }`, `· ...`, top-level);
     - Every intermediate `sorry`-skeleton is verified by real `repl_pool.lean_check(..., allow_sorry=True)`
       to satisfy `status == "incomplete"` with non-empty `goals` and 0 compiler errors!
  3. `curriculum_rl_states`:
     - `Tier 1` (last 1-2 `have`s stubbed as `sorry` in a real Turn-1 `lean_check` prefix + real `goals`)
     - `Tier 2` (2-4 `have`s stubbed as `sorry` in a real Turn-1 `lean_check` prefix + real `goals`)
"""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import re
import time
from pathlib import Path
from typing import Any

from exact_repl_verifier import ExactReplPool, proof_problem


def format_user_prompt(stmt: str, stmt_zh: str = "") -> str:
    zh = (stmt_zh or "").strip() or "（无中文题面）"
    return f"题目：{zh}\n\nLean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{stmt}\n```"

STD_SKIP_IDENTS = {
    "by", "have", "let", "show", "exact", "apply", "refine", "intro", "intros", "rcases", "obtain",
    "constructor", "left", "right", "use", "simp", "only", "rw", "rfl", "ring", "ring_nf", "norm_num",
    "linarith", "nlinarith", "omega", "positivity", "field_simp", "push_cast", "norm_cast", "exact_mod_cast",
    "calc", "induction", "cases", "fun", "if", "then", "else", "match", "with", "at", "this", "from",
    "classical", "decide", "fin_cases", "interval_cases", "ext", "congr", "change", "suffices",
    "aesop", "tauto", "trivial", "assumption", "contradiction", "exfalso", "specialize", "clear", "rename_i",
    "unfold", "dsimp", "simpa", "rintro", "set", "choose", "contrapose", "by_contra", "by_cases", "push_neg",
    "gcongr", "mono", "congr_arg", "congr_fun", "symm", "trans", " sorry", "sorry",
    "Real", "Nat", "Int", "Rat", "Finset", "Set", "List", "Polynomial", "Complex", "Matrix", "Multiset",
    "And.intro", "And.left", "And.right", "Or.inl", "Or.inr", "Iff.intro", "Iff.mp", "Iff.mpr",
}

QUAL_OR_UNDER_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_']*(?:\.[A-Za-z][A-Za-z0-9_']*)+|[a-z][A-Za-z0-9_']*_[A-Za-z0-9_'₀₁₂]+)\b"
)
LOCAL_BINDER_RE = re.compile(r"\b(?:have|let|set|theorem|lemma|def)\s+([A-Za-z_][A-Za-z0-9_']*)")
SINGLE_LINE_HAVE_RE = re.compile(r"^(\s*)(have\s+[^\n]+?:=\s*by)\s+(\S.*)$")
MULTI_LINE_HAVE_START_RE = re.compile(r"^(\s*)have\s+[A-Za-z_][A-Za-z0-9_']*\b")


def extract_candidate_mathlib_idents(stmt: str, proof: str) -> list[str]:
    local_names = set(LOCAL_BINDER_RE.findall(stmt)) | set(LOCAL_BINDER_RE.findall(proof))
    for tok in re.findall(r"\(([A-Za-z_][A-Za-z0-9_']*)\s*:", stmt):
        local_names.add(tok)
    seen: list[str] = []
    for m in QUAL_OR_UNDER_RE.finditer(proof):
        ident = m.group(1)
        root = ident.split(".")[0]
        if ident in STD_SKIP_IDENTS or ident in local_names or root in local_names:
            continue
        if len(root) == 1 and "." in ident:
            # e.g. `x.natAbs` or `hf.symm` (dot-notation on a 1-letter local variable)
            continue
        if ident.startswith(("h_", "hx_", "hy_", "hz_", "hn_", "hk_")):
            continue
        if ident not in seen:
            seen.append(ident)
    return seen[:6]


def mutate_ident_near_miss(ident: str) -> str:
    if "₀" in ident:
        return ident.replace("₀", "")
    if ident.endswith("_distrib"):
        return ident[:-8] + "_eq"
    if ident.endswith("_iff"):
        return ident[:-4] + "_eq"
    if ident.endswith("_eq"):
        return ident[:-3] + "_iff"
    if "." in ident:
        ns, tail = ident.rsplit(".", 1)
        return f"{ns}.{tail}_aux_v4"
    return ident + "_aux_v4"


def find_have_by_blocks(proof: str) -> list[tuple[int, int, str]]:
    """Locate `(start_line_idx, end_line_idx_exclusive, sorry_replacement_block)` for `have ... := by` blocks."""
    lines = proof.splitlines()
    n = len(lines)
    blocks: list[tuple[int, int, str]] = []
    i = 0
    while i < n:
        ln = lines[i]
        m1 = SINGLE_LINE_HAVE_RE.match(ln)
        if m1:
            indent_s, head_s, body_s = m1.group(1), m1.group(2), m1.group(3).strip()
            if body_s != "sorry":
                blocks.append((i, i + 1, f"{indent_s}{head_s} sorry"))
            i += 1
            continue

        m2 = MULTI_LINE_HAVE_START_RE.match(ln)
        if m2:
            ind = len(m2.group(1))
            # Header may span 1..3 lines until a line ending with `:= by`
            hdr_end = -1
            for k in range(i, min(n, i + 4)):
                stripped_k = re.sub(r"--.*$", "", lines[k]).rstrip()
                if k > i and stripped_k and (len(lines[k]) - len(lines[k].lstrip())) <= ind and not stripped_k.startswith((":", "|", "=")):
                    break
                if stripped_k.endswith(":= by"):
                    hdr_end = k
                    break
            if hdr_end >= i:
                j = hdr_end + 1
                last_body = hdr_end
                while j < n:
                    raw_j = lines[j]
                    st_j = raw_j.strip()
                    if not st_j or st_j.startswith("--"):
                        j += 1
                        continue
                    ind_j = len(raw_j) - len(raw_j.lstrip())
                    if ind_j > ind:
                        last_body = j
                        j += 1
                    else:
                        break
                if last_body > hdr_end:
                    hdr_text = "\n".join(lines[i : hdr_end + 1])
                    sorry_line = (" " * (ind + 2)) + "sorry"
                    blocks.append((i, last_body + 1, f"{hdr_text}\n{sorry_line}"))
                    i = last_body + 1
                    continue
        i += 1
    return blocks


def replace_selected_blocks(proof: str, blocks: list[tuple[int, int, str]], indices_to_stub: set[int]) -> str:
    lines = proof.splitlines()
    out_lines: list[str] = []
    cur = 0
    for b_idx, (st, ed, rep) in enumerate(blocks):
        if b_idx not in indices_to_stub or st < cur:
            continue
        out_lines.extend(lines[cur:st])
        out_lines.extend(rep.splitlines())
        cur = ed
    out_lines.extend(lines[cur:])
    return "\n".join(out_lines)


def _make_oai_traj(
    system_prompt: str,
    stmt: str,
    stmt_zh: str,
    turns: list[tuple[str, dict[str, Any], dict[str, Any]]],
    final_proof: str,
) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
    ]
    for idx, (fname, fargs, tool_out) in enumerate(turns, 1):
        cid = f"call_v7_{idx}"
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": fname, "arguments": json.dumps(fargs, ensure_ascii=False)},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "name": fname,
                "content": json.dumps(tool_out, ensure_ascii=False),
            }
        )
    sub_id = "call_v7_submit"
    msgs.append(
        {
            "role": "assistant",
            "content": "",
            "skip_loss": True,
            "tool_calls": [
                {
                    "id": sub_id,
                    "type": "function",
                    "function": {"name": "submit", "arguments": json.dumps({"proof": final_proof}, ensure_ascii=False)},
                }
            ],
        }
    )
    msgs.append(
        {
            "role": "tool",
            "tool_call_id": sub_id,
            "name": "submit",
            "content": json.dumps({"status": "submitted"}, ensure_ascii=False),
        }
    )
    return msgs


def synthesize_v7_official_assets(
    held_in_rows: list[dict[str, Any]],
    system_prompt: str,
    eval50_ids: set[str],
    tc_dir: str,
    repl_bin: str,
    mathlib_ws: str,
    pool_size: int = 12,
) -> dict[str, Any]:
    t0 = time.time()
    extra = {
        "LEAN_SYSROOT": tc_dir,
        "LD_LIBRARY_PATH": f"{tc_dir}/lib/lean:" + (Path("/").anchor and ""),
        "PATH": f"{tc_dir}/bin",
    }
    import os

    extra["LD_LIBRARY_PATH"] = os.path.join(tc_dir, "lib", "lean") + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    extra["PATH"] = os.path.join(tc_dir, "bin") + ":" + os.environ.get("PATH", "")

    pool = ExactReplPool(
        lake="DIRECT",
        repl_bin=repl_bin,
        workspace=Path(mathlib_ws),
        size=pool_size,
        timeout=30.0,
        env_extra=extra,
    )

    query_sft_trajs: list[dict[str, Any]] = []
    subgoal_sft_trajs: list[dict[str, Any]] = []
    curriculum_states: list[dict[str, Any]] = []
    verified_ref_count = 0

    def _process_one(row: dict[str, Any]) -> tuple[bool, list[dict], list[dict], list[dict]]:
        rid = str(row["id"])
        assert rid not in eval50_ids, f"Forbidden eval50 task in held_in_rows: {rid}"
        stmt = row["statement"]
        stmt_zh = row.get("statement_zh", "")
        ref = (row.get("reference_proof") or "").strip()
        if not ref or proof_problem(ref, allow_sorry=False) is not None:
            return False, [], [], []

        chk_ref = pool.lean_check(stmt, ref, allow_sorry=False)
        if chk_ref.get("status") != "proved":
            return False, [], [], []

        q_out: list[dict] = []
        sg_out: list[dict] = []
        cur_out: list[dict] = []

        # 1. Real-REPL `lean_query` discovery & unknown-identifier repair trajectories
        cands = extract_candidate_mathlib_idents(stmt, ref)
        valid_sigs: list[tuple[str, dict[str, Any]]] = []
        for ident in cands[:3]:
            qr = pool.lean_query(f"#check {ident}")
            qmsgs = qr.get("messages", [])
            if qmsgs and not any(m.get("severity") == "error" for m in qmsgs):
                valid_sigs.append((ident, qr))
            if len(valid_sigs) >= 2:
                break

        if valid_sigs:
            q_code = "\n".join(f"#check {id_s}" for id_s, _ in valid_sigs)
            q_res = valid_sigs[0][1] if len(valid_sigs) == 1 else pool.lean_query(q_code)
            if q_res.get("messages") and not any(m.get("severity") == "error" for m in q_res["messages"]):
                # Pattern 1A: 2-turn proactive lean_query -> lean_check(proved)
                q_out.append(
                    {
                        "id": f"{rid}_v7_q2",
                        "base_id": rid,
                        "source": "v7_real_lean_query_proactive",
                        "statement": stmt,
                        "statement_zh": stmt_zh,
                        "num_turns": 2,
                        "messages": _make_oai_traj(
                            system_prompt,
                            stmt,
                            stmt_zh,
                            [("lean_query", {"code": q_code}, q_res), ("lean_check", {"proof": ref}, chk_ref)],
                            ref,
                        ),
                    }
                )
                # Pattern 1B: 3-turn mutated unknown identifier -> lean_query(#check) -> lean_check(proved)
                target_id, single_qr = valid_sigs[0]
                bad_id = mutate_ident_near_miss(target_id)
                mut_proof = re.sub(r"\b" + re.escape(target_id) + r"\b", bad_id, ref, count=1)
                if mut_proof != ref and proof_problem(mut_proof, allow_sorry=True) is None:
                    err_res = pool.lean_check(stmt, mut_proof, allow_sorry=True)
                    err_txt = " ".join(m.get("text", "") for m in err_res.get("messages", []))
                    if err_res.get("status") == "error" and ("unknown" in err_txt.lower() or "mismatch" in err_txt.lower()):
                        q_out.append(
                            {
                                "id": f"{rid}_v7_q3_err",
                                "base_id": rid,
                                "source": "v7_real_lean_query_error_repair",
                                "statement": stmt,
                                "statement_zh": stmt_zh,
                                "num_turns": 3,
                                "messages": _make_oai_traj(
                                    system_prompt,
                                    stmt,
                                    stmt_zh,
                                    [
                                        ("lean_check", {"proof": mut_proof}, err_res),
                                        ("lean_query", {"code": f"#check {target_id}"}, single_qr),
                                        ("lean_check", {"proof": ref}, chk_ref),
                                    ],
                                    ref,
                                ),
                            }
                        )

        # 2. Indentation-aware `have ... := by sorry` subgoal skeletons & Reverse-Curriculum RL states
        blocks = find_have_by_blocks(ref)
        if blocks:
            k_tot = len(blocks)
            # Tier 1 skeleton: stub ONLY the last 1 (or last 2 if k_tot>=3) `have` blocks
            t1_idxs = {k_tot - 1} if k_tot <= 2 else {k_tot - 2, k_tot - 1}
            t1_skel = replace_selected_blocks(ref, blocks, t1_idxs)
            t1_res = None
            if t1_skel != ref and proof_problem(t1_skel, allow_sorry=True) is None:
                r_try = pool.lean_check(stmt, t1_skel, allow_sorry=True)
                if r_try.get("status") == "incomplete" and r_try.get("goals"):
                    t1_res = r_try

            # Tier 2 skeleton: stub up to 4 `have` blocks (coarse skeleton)
            t2_idxs = set(range(max(0, k_tot - min(4, k_tot)), k_tot))
            t2_res = None
            t2_skel = ""
            if len(t2_idxs) > len(t1_idxs):
                t2_skel = replace_selected_blocks(ref, blocks, t2_idxs)
                if t2_skel != ref and proof_problem(t2_skel, allow_sorry=True) is None:
                    r_try2 = pool.lean_check(stmt, t2_skel, allow_sorry=True)
                    if r_try2.get("status") == "incomplete" and r_try2.get("goals"):
                        t2_res = r_try2

            if t2_res is not None and t1_res is not None:
                # 3-turn coarse skeleton -> partial fill -> full proved!
                sg_out.append(
                    {
                        "id": f"{rid}_v7_sg3",
                        "base_id": rid,
                        "source": "v7_real_have_sorry_3turn",
                        "statement": stmt,
                        "statement_zh": stmt_zh,
                        "num_turns": 3,
                        "messages": _make_oai_traj(
                            system_prompt,
                            stmt,
                            stmt_zh,
                            [
                                ("lean_check", {"proof": t2_skel}, t2_res),
                                ("lean_check", {"proof": t1_skel}, t1_res),
                                ("lean_check", {"proof": ref}, chk_ref),
                            ],
                            ref,
                        ),
                    }
                )
            elif t1_res is not None:
                # 2-turn sorry-skeleton -> full proved!
                sg_out.append(
                    {
                        "id": f"{rid}_v7_sg2",
                        "base_id": rid,
                        "source": "v7_real_have_sorry_2turn",
                        "statement": stmt,
                        "statement_zh": stmt_zh,
                        "num_turns": 2,
                        "messages": _make_oai_traj(
                            system_prompt,
                            stmt,
                            stmt_zh,
                            [("lean_check", {"proof": t1_skel}, t1_res), ("lean_check", {"proof": ref}, chk_ref)],
                            ref,
                        ),
                    }
                )

            # Build authentic Turn-1 prefix Reverse-Curriculum RL problem states (`active_mask=False` on prefix!)
            if t1_res is not None:
                cid1 = "call_pref_t1"
                cur_out.append(
                    {
                        "id": f"{rid}__tier1",
                        "base_id": rid,
                        "source": "official_train_curriculum_tier1",
                        "curriculum_tier": 1,
                        "statement": stmt,
                        "statement_zh": stmt_zh,
                        "priority_weight": 3,
                        "prefix_messages": [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": cid1,
                                        "type": "function",
                                        "function": {"name": "lean_check", "arguments": json.dumps({"proof": t1_skel}, ensure_ascii=False)},
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": cid1,
                                "name": "lean_check",
                                "content": json.dumps(t1_res, ensure_ascii=False),
                            },
                        ],
                    }
                )
            if t2_res is not None:
                cid2 = "call_pref_t2"
                cur_out.append(
                    {
                        "id": f"{rid}__tier2",
                        "base_id": rid,
                        "source": "official_train_curriculum_tier2",
                        "curriculum_tier": 2,
                        "statement": stmt,
                        "statement_zh": stmt_zh,
                        "priority_weight": 3,
                        "prefix_messages": [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": cid2,
                                        "type": "function",
                                        "function": {"name": "lean_check", "arguments": json.dumps({"proof": t2_skel}, ensure_ascii=False)},
                                    }
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": cid2,
                                "name": "lean_check",
                                "content": json.dumps(t2_res, ensure_ascii=False),
                            },
                        ],
                    }
                )

        return True, q_out, sg_out, cur_out

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_size) as ex:
            for ok_ref, q_l, sg_l, cur_l in ex.map(_process_one, held_in_rows):
                if ok_ref:
                    verified_ref_count += 1
                query_sft_trajs.extend(q_l)
                subgoal_sft_trajs.extend(sg_l)
                curriculum_states.extend(cur_l)
    finally:
        pool.close()

    stats = {
        "held_in_official_input": len(held_in_rows),
        "verified_clean_official_refs": verified_ref_count,
        "real_lean_query_sft_trajs": len(query_sft_trajs),
        "real_have_sorry_sft_trajs": len(subgoal_sft_trajs),
        "reverse_curriculum_rl_states": len(curriculum_states),
        "tier1_states": sum(1 for x in curriculum_states if x["curriculum_tier"] == 1),
        "tier2_states": sum(1 for x in curriculum_states if x["curriculum_tier"] == 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return {
        "stats": stats,
        "query_sft_trajs": query_sft_trajs,
        "subgoal_sft_trajs": subgoal_sft_trajs,
        "curriculum_states": curriculum_states,
    }
