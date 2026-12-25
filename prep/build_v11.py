"""Offline, reproducible training-only split and compact next-action SFT for V11."""

import gzip
import json
import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from rsijudge import Env
from rsijudge.topics.lean_prover.lean import Spliced, proof_problem, theorem_name
from agent_v11.run import PROVED_REMINDER, system_prompt

ROOT = Path(__file__).resolve().parent
V9 = ROOT / "v9_mathlib_distill_pkg"
ASSETS = ROOT / "v10_assets"
OUT = ROOT / "data" / "v11"
SEED = 411
CHECK = ["lean_check", "lean_query"]


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def key(statement):
    # Ignore theorem renames and formatting for split and deduplication.
    return re.sub(r"\s+", "", re.sub(r"\b(theorem|lemma)\s+[^\s(:{\[]+", "theorem ", statement))


def split(pool):
    """Stratify by formal statement length; no use of reference proofs."""
    rows = sorted(pool, key=lambda r: (len(r["statement"]), r["id"]))
    rng = random.Random(SEED)
    short, full = [], []
    for i in range(4):
        chosen = rng.sample(rows[len(rows) * i // 4 : len(rows) * (i + 1) // 4], 15)
        short.extend(chosen[:3])
        full.extend(chosen)
    return short, full


def args_of(msg):
    raw = msg["tool_calls"][0]["function"]["arguments"]
    return json.loads(raw) if isinstance(raw, str) else raw


def example(row, target, tools, kind):
    """Use the same history, reminder and tool menu as inference. Only the last action has loss."""
    ms = deepcopy(row["messages"][: target + 1])
    ms[0]["content"] = system_prompt()
    for m in ms[:-1]:
        if m["role"] == "assistant":
            m["skip_loss"] = True
            m.pop("reasoning_content", None)
    ms[-1].pop("skip_loss", None)
    if kind == "submit":
        ms.insert(-1, {"role": "user", "content": PROVED_REMINDER})
    return {
        "id": row["id"] + "_" + kind,
        "source": row["source"],
        "kind": kind,
        "statement": row["statement"],
        "tool_names": tools,
        "messages": ms,
    }


def main():
    raw = read(V9 / "held_in_official_293.jsonl.gz")
    if not all(re.fullmatch(r"train_\d+", r["id"]) for r in raw):
        raise ValueError("Only official training IDs are allowed")
    pool = [{k: r[k] for k in ("id", "statement", "statement_zh")} for r in raw]
    if len({r["id"] for r in pool}) != len(pool) or len({key(r["statement"]) for r in pool}) != len(pool):
        raise ValueError("Duplicate train IDs or statements")
    smoke, held = split(pool)
    hold_keys = {key(r["statement"]) for r in held}
    official = {r["statement"] for r in pool}
    write(OUT / "eval60/train.jsonl", held)
    write(OUT / "smoke12/train.jsonl", smoke)
    env = Env("lean_prover", mode="train")
    (OUT / "tools.json").write_text(
        json.dumps(env.tool_schemas, ensure_ascii=False, indent=2), encoding="utf8"
    )
    env.topic.close()

    sources = [
        (ASSETS / "rl_v8_onpolicy_golden_trajs.jsonl.gz", "on_policy"),
        (V9 / "sft_v6.jsonl.gz", "official"),
        (ASSETS / "synth_v7_sft_trajs.jsonl.gz", "synthetic"),
        (ASSETS / "hard_goedel_verified_subgoal_v9.jsonl.gz", "hard_subgoal"),
        (ASSETS / "hard_goedel_verified_direct_v9.jsonl.gz", "hard_direct"),
    ]
    groups = defaultdict(list)
    audit = {}
    for path, origin in sources:
        counts = Counter()
        for r in read(path):
            ms = r["messages"]
            stmt = r.get("statement") or ms[1]["content"].split("```lean\n")[-1].rsplit("\n```", 1)[0]
            r["statement"] = stmt
            counts["rows"] += 1
            actions = [
                (i, m["tool_calls"][0]["function"]["name"], json.loads(ms[i + 1]["content"]))
                for i, m in enumerate(ms)
                if m.get("tool_calls")
            ]
            for i, name, out in actions:
                if not ms[i].get("skip_loss"):
                    counts[name + "_" + out.get("status", "lookup")] += 1
            if any(
                re.search(
                    r"<(?:tool_call>|tool_response>|function=|\|im_|/?think>)",
                    m.get("reasoning_content") or "",
                )
                for m in ms
            ):
                counts["excluded_embedded_markup"] += 1
                continue
            if origin in {"official", "synthetic"} and stmt not in official:
                continue
            if origin == "on_policy" and stmt not in official and "minif2f_valid" not in r["source"]:
                continue
            if key(stmt) in hold_keys or not theorem_name(stmt) or stmt not in ms[1]["content"]:
                continue
            index, last, result = actions[-2]
            if last != "lean_check" or result.get("status") != "proved" or actions[-1][1] != "submit":
                continue
            proof = args_of(ms[index])["proof"]
            if (
                not proof.strip()
                or len(proof) > 1500
                or proof != args_of(ms[actions[-1][0]])["proof"]
                or proof_problem(Spliced(stmt, proof).body)
                or len(actions) > 5
            ):
                continue
            if any(m.get("role") == "user" for m in ms[2:]):
                continue
            if any(a[1] == b[1] == "lean_query" for a, b in zip(actions, actions[1:])):
                continue
            if origin == "official":
                group = {"official_direct": "direct", "official_error_repair": "repair"}.get(r["source"])
            elif origin == "synthetic":
                group = {
                    "v7_real_have_sorry_2turn": "scaffold",
                    "v7_real_have_sorry_3turn": "scaffold",
                    "v7_real_lean_query_error_repair": "lookup",
                }.get(r["source"])
            else:
                group = origin
            if group:
                groups[group].append((r, actions))
        audit[path.name] = dict(counts)

    rng = random.Random(SEED)
    used, examples, picked = set(), [], Counter()
    # At most one source trajectory per statement. Additional actions below are explicit.
    quotas = {
        "on_policy": 24,
        "repair": 32,
        "scaffold": 20,
        "lookup": 8,
        "direct": 20,
        "hard_subgoal": 16,
        "hard_direct": 24,
    }
    for name, quota in quotas.items():
        candidates = groups[name]
        rng.shuffle(candidates)
        for r, actions in candidates:
            if picked[name] >= quota:
                break
            statement_key = key(r["statement"])
            if statement_key in used:
                continue
            used.add(statement_key)
            picked[name] += 1
            examples.append(example(r, actions[-2][0], CHECK, "proved"))
            if name == "lookup":
                examples.append(example(r, actions[-3][0], CHECK, "lookup"))
            if name == "hard_subgoal":
                examples.append(example(r, actions[0][0], CHECK, "scaffold"))
            if len(used) % 6 == 0:
                examples.append(example(r, actions[-1][0], ["submit"], "submit"))
    if used & hold_keys or picked != Counter(quotas):
        raise ValueError(f"Check dataset composition: {picked}, requested {quotas}")
    rng.shuffle(examples)
    write(OUT / "train_sft.jsonl", examples)
    summary = {
        "seed": SEED,
        "pool": len(pool),
        "held": len(held),
        "distinct_train": len(used),
        "overlap": len(used & hold_keys),
        "examples": len(examples),
        "selected": dict(picked),
        "actions": dict(Counter(r["kind"] for r in examples)),
        "raw_unmasked_actions": audit,
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
