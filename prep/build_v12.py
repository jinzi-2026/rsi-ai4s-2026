"""Offline, train-only V12 next-action examples. No test data, provider or sampling."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import random

from rsijudge.topics.lean_prover.lean import Spliced, proof_problem, theorem_name
from agent_v12.run import DEFAULT_BUDGET, PROVED_REMINDER, Progress, context, opening
from build_v11 import ASSETS, V9, OUT as V11, args_of, key, read, split, write


OUT = V11.parent / "v12"
SEED = 412
# One target action per example. A repeated error only appears in the prompt.
QUOTAS = {"repair": 56, "pivot": 56, "lookup": 48, "apply": 48,
          "goal": 96, "direct": 152, "submit": 56}


def message(name, args, i):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call_{i}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def prepare(row, statement, zh):
    ms = row["messages"]
    actions = [(m["tool_calls"][0]["function"]["name"], args_of(m), json.loads(ms[i+1]["content"]))
               for i, m in enumerate(ms) if m.get("tool_calls")]
    if len(actions) < 2 or len(actions) > 5:
        return []
    check, args, result = actions[-2]
    proof = args.get("proof", "")
    if (check != "lean_check" or result.get("status") != "proved" or
            not proof.strip() or len(proof) > 1200 or proof_problem(Spliced(statement, proof).body)
            or actions[-1][0] != "submit" or actions[-1][1].get("proof") != proof):
        return []
    if not theorem_name(statement) or statement not in ms[1]["content"]:
        return []
    if any(token in json.dumps(actions, ensure_ascii=False)
           for token in ("<tool_call>", "<|im_", "<think>", "</think>", "<tool_response>")):
        return []
    if any(action[0] not in ("lean_check", "lean_query") or
           len(json.dumps(action[1], ensure_ascii=False)) > 2200 or
           len(json.dumps(action[2], ensure_ascii=False)) > 3500
           for action in actions[:-2]):
        return []
    initial = opening(statement, zh)
    examples = []

    def add(kind, past, target):
        hist = deepcopy(initial)
        st = Progress()
        for i, (name, args, out) in enumerate(past):
            hist.extend([message(name, args, i),
                         {"role": "tool", "tool_call_id": f"call_{i}",
                          "content": json.dumps(out, ensure_ascii=False)}])
            st.observe(name, args, out)
            hint = PROVED_REMINDER if st.proved else st.guidance(DEFAULT_BUDGET - st.used)
            hist.append({"role": "user", "content": hint})
        view = context(hist, st, bool(st.proved))
        for m in view:
            if m["role"] == "assistant":
                m["skip_loss"] = True
        menu = ["submit"] if st.proved else ["lean_check"] if st.pause_query else ["lean_check", "lean_query"]
        if target[0] not in menu:
            return
        view.append(message(target[0], target[1], len(past)))
        examples.append({"id": f"{row['id']}_{kind}", "kind": kind, "source": row["source"],
                         "statement": statement, "tool_names": menu, "messages": view})

    past = actions[:-2]
    if not past:
        add("direct", [], actions[-2])
    elif past[-1][0] == "lean_check" and past[-1][1].get("proof") != proof:
        if past[-1][2].get("status") == "error":
            add("repair", past, actions[-2])
            # Reuse a training error to simulate a loop, never as the next-action label.
            add("pivot", past + [past[-1]], actions[-2])
        elif past[-1][2].get("status") == "incomplete":
            add("goal", past, actions[-2])
    elif past[-1][0] == "lean_query" and not past[-1][2].get("error") and len(past) >= 2:
        add("lookup", past[:-1], past[-1])
        add("apply", past, actions[-2])
    add("submit", [actions[-2]], actions[-1])
    return examples


def main():
    # Only the frozen training bank and previously verified public demonstrations.
    pool = read(V9 / "held_in_official_293.jsonl.gz")
    if not all(r["id"].startswith("train_") for r in pool):
        raise ValueError("Non-training problem")
    _, held = split(pool)
    excluded = {key(r["statement"]) for r in held}
    saved = {key(json.loads(line)["statement"])
             for line in (V11 / "eval60/train.jsonl").read_text(encoding="utf8").splitlines()}
    if excluded != saved or len(saved) != 60:
        raise ValueError("Validation split differs from the V11 benchmark")
    official = {r["statement"]: r.get("statement_zh") for r in pool}
    groups = defaultdict(list)
    for path, allowed in [
        (V9 / "sft_v6.jsonl.gz", {"official_direct", "official_error_repair", "official_skel_complete"}),
        (ASSETS / "synth_v7_sft_trajs.jsonl.gz",
         {"v7_real_lean_query_error_repair", "v7_real_have_sorry_2turn", "v7_real_have_sorry_3turn"}),
        (ASSETS / "hard_goedel_verified_direct_v9.jsonl.gz", {"v9_hard_goedel_direct"}),
        (ASSETS / "hard_goedel_verified_subgoal_v9.jsonl.gz", {"v9_hard_goedel_have_sorry"}),
    ]:
        for row in read(path):
            if row["source"] not in allowed:
                continue
            stmt = row.get("statement") or row["messages"][1]["content"].split("```lean\n")[-1].rsplit("\n```", 1)[0]
            if key(stmt) in excluded or (not row["source"].startswith("v9_") and stmt not in official):
                continue
            for example in prepare(row, stmt, official.get(stmt)):
                groups[example["kind"]].append(example)
    rng = random.Random(SEED)
    selected = []
    frequency = Counter()
    for kind, quota in QUOTAS.items():
        candidates = groups[kind]
        rng.shuffle(candidates)
        # Prefer new statements and keep at most one label of each kind per theorem.
        candidates.sort(key=lambda r: frequency[key(r["statement"])])
        used = set()
        for ex in candidates:
            k = key(ex["statement"])
            if k in used:
                continue
            used.add(k)
            frequency[k] += 1
            selected.append(ex)
            if len(used) == quota:
                break
        if len(used) != quota:
            raise ValueError(f"Not enough distinct {kind} examples ({len(used)} of {quota})")
    if excluded.intersection(frequency) or len({r["id"] for r in selected}) != len(selected):
        raise ValueError("Held-out overlap or duplicate example IDs")
    rng.shuffle(selected)
    write(OUT / "train_sft.jsonl", selected)
    (OUT / "tools.json").write_bytes((V11 / "tools.json").read_bytes())
    audit = {"seed": SEED, "examples": len(selected), "statements": len(frequency),
             "validation_statements": len(excluded), "overlap": len(excluded.intersection(frequency)),
             "actions": QUOTAS, "sources": dict(Counter(r["source"] for r in selected)),
             "sha256": hashlib.sha256((OUT / "train_sft.jsonl").read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
