"""Recheck distinct supervised labels with the train-mode SDK only, never a model."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time

from rsijudge import Env
from rsijudge.topics.lean_prover.lean import Spliced, proof_problem
from agent_v12.run import _install_windows_compat_if_needed
from build_v11 import args_of, key
from check_round import records

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "data/v12"


def label(row):
    m = row["messages"][-1]
    name = m["tool_calls"][0]["function"]["name"]
    data = args_of(m)
    if name == "lean_query":
        if set(data) != {"code"} or not re.fullmatch(r"#check\s+[\w.']+", data["code"].strip()):
            raise ValueError(f"Unexpected query in {row['id']}")
    elif name in ("lean_check", "submit"):
        name = "lean_check"
        if set(data) != {"proof"} or proof_problem(Spliced(row["statement"], data["proof"]).body):
            raise ValueError(f"Invalid training target {row['id']}")
    else:
        raise ValueError(name)
    val = json.dumps([row["statement"], name, data], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(val.encode()).hexdigest(), name, data


def check_one(env, row):
    digest, name, data = label(row)
    task = env.task({"statement": row["statement"], "statement_zh": ""}, task_id="audit_" + digest[:16])
    out = json.loads(task.call_tool(name, data))
    err = out.get("error") or {}
    messages = out.get("messages", [])
    errors = [m for m in messages if m.get("severity") == "error"]
    if name == "lean_query":
        ok = not err and not errors and any(m.get("text", "").strip() for m in messages)
    else:
        ok = not err and not errors and out.get("status") == "proved"
    return {"sha256": digest, "action": name, "ok": ok,
            "result": err.get("code") or out.get("status") or ("lookup" if ok else "lookup_error"),
            "error": (str(err.get("message") or (errors[0].get("text", "") if errors else "")))[:220]}


def audit(dataset, folder, workers):
    if os.environ.get("RSIJUDGE_LEAN_REMOTE"):
        raise ValueError("Use a local Lean environment")
    _install_windows_compat_if_needed()
    src = dataset / "train_sft.jsonl"
    hold = {key(r["statement"]) for r in records(ROOT / "data/v11/eval60/train.jsonl")}
    groups = defaultdict(list)
    for row in records(src):
        if key(row["statement"]) in hold:
            raise ValueError("Held out example in training labels")
        groups[label(row)[0]].append(row)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "checks.jsonl"
    env = Env("lean_prover", mode="train", data_dir=ROOT/"data/v11/smoke12", output_dir=folder, attempts=1)
    start = time.monotonic()
    version = {"sdk": env.versions["sdk"], "topic": env.versions["topic"],
               "toolchain": (env.topic.workspace / "lean-toolchain").read_text().strip()}
    if version["toolchain"] != "leanprover/lean4:v4.36.0":
        raise ValueError("Wrong toolchain")
    done = {d["sha256"]:d for d in records(log) if d["sha256"] in groups
            and d.get("version") == version and d["ok"]} if log.is_file() else {}
    print(len(groups), "unique labels", len(done), "cached", version, flush=True)
    try:
        with log.open("a", encoding="utf8") as out, ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(check_one, env, rows[0]) for k, rows in groups.items() if k not in done]
            for future in as_completed(jobs):
                result = future.result()
                result["version"] = version
                done[result["sha256"]] = result
                print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
                if len(done) % 50 == 0 or len(done) == len(groups):
                    print(len(done), "checked", sum(1 for r in done.values() if not r["ok"]),
                          "rejected", round(time.monotonic() - start), "sec", flush=True)
    finally:
        env.topic.close()
    rejected = [r["id"] for k, items in groups.items() if not done[k]["ok"] for r in items]
    summary = {"dataset_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "version":version,
               "examples":sum(map(len, groups.values())), "distinct_targets":len(done),
               "results":dict(Counter(x["result"] for x in done.values())), "rejected_ids":sorted(rejected)}
    (folder/"labels.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n",encoding="utf8")
    print("Rejected labels:", len(rejected), flush=True)
    return int(bool(rejected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=DEFAULT / "audit")
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    raise SystemExit(audit(args.data, args.out, args.workers))
