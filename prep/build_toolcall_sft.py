"""Build OpenAI function-calling SFT trajectories aligned with the official lean_prover Agent.

Reads a proof JSONL ({id, statement, statement_zh, reference_proof}) — e.g. verified Goedel
or official train.jsonl — and emits multi-turn chat+tool_calls trajectories matching:
  - System prompt: handoff/ai4s-kit/agents/lean_prover/prompts/system.md
  - User prompt:   exact template from handoff/ai4s-kit/agents/lean_prover/run.py
  - Tool schemas:  exported from rsijudge.Env("lean_prover", mode="train", ...)
  - Tool returns:  exact JSON shapes documented in topics/lean_prover.md

Optionally merges real error-repair pairs via --repairs <repairs.jsonl>, where each line is:
  {
    "id": "...",
    "statement": "...",
    "statement_zh": "...",
    "turns": [
      {"proof": "<attempt 1>", "check_result": {"status": "error", "messages": [...], "goals": []}},
      {"proof": "<final proof>", "check_result": {"status": "proved", "messages": [], "goals": [], "axioms": [...]}}
    ]
  }

Usage:
  D:\\miniconda3\\python.exe -X utf8 build_toolcall_sft.py `
      --input data/goedel_static_checked/verified.jsonl `
      --out data/goedel_toolcall_sft/train.jsonl `
      --tools-out data/goedel_toolcall_sft/tools.json `
      --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rsijudge import Env

HERE = Path(__file__).resolve().parent
KIT_ROOT = HERE.parent / "handoff" / "ai4s-kit"
SYSTEM_PROMPT_PATH = KIT_ROOT / "agents" / "lean_prover" / "prompts" / "system.md"
ALLOWED_AXIOMS = ["propext", "Classical.choice", "Quot.sound"]


def format_user_prompt(statement: str, statement_zh: str = "") -> str:
    zh = statement_zh.strip() if statement_zh else "（无中文题面）"
    return f"题目：{zh}\n\nLean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{statement}\n```"


def make_tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


def build_direct_trajectory(row: dict, system_prompt: str, rng: random.Random) -> dict:
    """Single clean pass: lean_check(proof) -> proved -> submit(proof) -> accepted."""
    rec_id = str(row["id"])
    stmt = row["statement"]
    stmt_zh = row.get("statement_zh", "") or ""
    proof = row["reference_proof"]
    axioms = row.get("axioms") or ALLOWED_AXIOMS

    c1 = f"call_{rec_id}_1"
    c2 = f"call_{rec_id}_2"

    check_res = {
        "status": "proved",
        "messages": [],
        "goals": [],
        "axioms": axioms,
    }
    submit_res = {
        "status": "accepted",
        "proof": proof,
        "message": "证明已记录，本题交互结束。",
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [make_tool_call(c1, "lean_check", {"proof": proof})],
        },
        {
            "role": "tool",
            "tool_call_id": c1,
            "name": "lean_check",
            "content": json.dumps(check_res, ensure_ascii=False),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [make_tool_call(c2, "submit", {"proof": proof})],
        },
        {
            "role": "tool",
            "tool_call_id": c2,
            "name": "submit",
            "content": json.dumps(submit_res, ensure_ascii=False),
        },
        {
            "role": "assistant",
            "content": "证明已通过 lean_check 核验并提交。",
        },
    ]
    return {
        "id": rec_id,
        "source": row.get("source", "direct_reference"),
        "num_tool_calls": 2,
        "messages": messages,
    }


def build_repair_trajectory(row: dict, system_prompt: str) -> dict | None:
    """Multi-turn error-repair trajectory ending in status=proved and submit."""
    turns = row.get("turns") or []
    if not turns or (turns[-1].get("check_result") or {}).get("status") != "proved":
        return None
    rec_id = str(row["id"])
    stmt = row["statement"]
    stmt_zh = row.get("statement_zh", "") or ""
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
    ]
    call_idx = 0
    final_proof = ""
    for turn in turns:
        call_idx += 1
        cid = f"call_{rec_id}_{call_idx}"
        proof = turn["proof"]
        final_proof = proof
        check_res = turn["check_result"]
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [make_tool_call(cid, "lean_check", {"proof": proof})],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "name": "lean_check",
                "content": json.dumps(check_res, ensure_ascii=False),
            }
        )

    call_idx += 1
    cid_sub = f"call_{rec_id}_{call_idx}"
    submit_res = {
        "status": "accepted",
        "proof": final_proof,
        "message": "证明已记录，本题交互结束。",
    }
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [make_tool_call(cid_sub, "submit", {"proof": final_proof})],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": cid_sub,
            "name": "submit",
            "content": json.dumps(submit_res, ensure_ascii=False),
        }
    )
    messages.append({"role": "assistant", "content": "证明已修正并通过 lean_check 核验提交。"})
    return {
        "id": rec_id,
        "source": "error_repair",
        "num_tool_calls": call_idx,
        "messages": messages,
    }


def export_tool_schemas(data_dir: Path, tools_out: Path) -> list[dict]:
    env = Env("lean_prover", mode="train", data_dir=str(data_dir), attempts=1, record=False)
    tools = env.tool_schemas
    tools_out.parent.mkdir(parents=True, exist_ok=True)
    tools_out.write_text(json.dumps(tools, ensure_ascii=False, indent=2), encoding="utf-8")
    return tools


def main() -> int:
    ap = argparse.ArgumentParser(description="Build OpenAI function-calling SFT data for lean_prover")
    ap.add_argument("--input", required=True, help="Input proof JSONL")
    ap.add_argument("--repairs", default=None, help="Optional error-repair JSONL")
    ap.add_argument("--out", required=True, help="Output SFT JSONL path")
    ap.add_argument("--tools-out", default=None, help="Output tools.json path (exported from rsijudge SDK)")
    ap.add_argument("--schema-data-dir", default=str(HERE / "data" / "minif2f_test"), help="Data dir used to instantiate Env for tool schemas")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of direct trajectories (0 = all)")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle output trajectories")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    with Path(args.input).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("reference_proof"):
                continue
            records.append(build_direct_trajectory(row, system_prompt, rng))
            if args.limit and len(records) >= args.limit:
                break

    n_direct = len(records)
    n_repair = 0
    if args.repairs:
        with Path(args.repairs).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                traj = build_repair_trajectory(json.loads(line), system_prompt)
                if traj is not None:
                    records.append(traj)
                    n_repair += 1

    if args.shuffle:
        rng.shuffle(records)

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tools_info = ""
    if args.tools_out:
        tools = export_tool_schemas(Path(args.schema_data_dir), Path(args.tools_out))
        tools_info = f", tools={len(tools)} -> {args.tools_out}"

    print(f"Wrote {len(records)} trajectories (direct={n_direct}, repair={n_repair}) -> {out_path}{tools_info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
