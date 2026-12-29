"""Compare exactly two samplers in a single local, train-mode SDK run."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import random
import time

from rsijudge import Env
from rsijudge.trajectory import validate_trajectories
from agent_v12 import run as agent
from build_v11 import key
from check_round import diagnostics, records, verify_v12_inputs

PREP = Path(__file__).resolve().parent
ARMS = ("v11", "v12")
SETTINGS = dict(max_turns=32, soft_tool_budget=12, context_limit=110592, context_window=131072,
                max_tokens=8192, temperature=.6, top_p=.95, no_thinking=False)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def paired_split(official_path):
    data = PREP / "data"
    held = list(records(data / "v11/eval60/train.jsonl"))
    pilot = list(records(data / "v11/smoke12/train.jsonl"))
    by_id = {r["id"]: r for r in held}
    excluded = {r["id"] for r in pilot}
    official = {r["id"]: r for r in records(official_path)}
    require(len(by_id) == len(held) == 60 and len(excluded) == len(pilot) == 12, "Invalid split")
    require(all(by_id[r["id"]] == r for r in pilot), "Pilot split changed")
    norm = {key(r["statement"]) for r in held}
    require(len(norm) == 60, "Repeated problem")
    for r in held:
        require(set(r) == {"id", "statement", "statement_zh"} and r["id"].startswith("train_")
                and all(official[r["id"]][k] == v for k, v in r.items()), "Not an official training row")
    hashes = {}
    for arm, n in zip(ARMS, (192, 512)):
        path = data / arm / "train_sft.jsonl"
        train = list(records(path))
        require(len(train) == n and norm.isdisjoint(key(r["statement"]) for r in train),
                "Training overlap or wrong dataset size")
        hashes[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    tasks = [r for r in held if r["id"] not in excluded]
    random.Random(42).shuffle(tasks)
    # The suffix is for dispatch only. The SDK passes identical statements to both agents.
    return [{**r, "id": r["id"] + "_" + a} for i, r in enumerate(tasks)
            for a in (ARMS if i % 2 == 0 else ARMS[::-1])], hashes


def prepare(folder, official_path):
    rows, hashes = paired_split(official_path)
    folder.mkdir(parents=True, exist_ok=False)
    dataset = folder / "train.jsonl"
    dataset.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    agent._install_windows_compat_if_needed()
    env = Env("lean_prover", mode="train", attempts=1, data_dir=folder, record=True, output_dir=folder)
    specs = env.topic.load_tasks("train")
    require(len(specs) == 96 and all(s.task_id == r["id"] and s.input == {
        "statement": r["statement"], "statement_zh": r["statement_zh"]} and
        s.answer == {"statement": r["statement"]} for r, s in zip(rows, specs)), "Unexpected SDK input")
    require((env.topic.workspace / "lean-toolchain").read_text().strip() == "leanprover/lean4:v4.36.0",
            "Wrong Lean version")
    plan = dict(revision=agent.REVISION, thinking_policy=agent.THINKING_POLICY, training_sha256=hashes,
                dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(), attempts=1, mode="train",
                code_sha256=agent.fingerprint(), options=SETTINGS, sdk=env.versions["sdk"],
                topic=env.versions["topic"], arms={r["id"]:r["id"].rsplit("_", 1)[1] for r in rows})
    return env, plan


def compare(folder):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    expect = plan["arms"]
    data = folder / "train.jsonl"
    require(hashlib.sha256(data.read_bytes()).hexdigest() == plan["dataset_sha256"], "Edited dataset")
    sources = {r["id"]:{k:v for k,v in r.items() if k != "id"} for r in records(data)}
    require(len(expect) == len(sources) == summary["total"] == 96 and set(sources) == set(expect)
            and all(tid.endswith("_" + a) and a in ARMS and
                    sources[tid.rsplit("_", 1)[0]+"_v11"] == sources[tid.rsplit("_", 1)[0]+"_v12"]
                    for tid, a in expect.items()), "Invalid pairing")
    failed = set(summary["failed_task_ids"])
    (path,) = folder.glob("lean_prover/train-*/trajectories.jsonl")
    errors = validate_trajectories(path, expected=summary["finished"])
    require(not errors, str(errors[:2]))
    rows = list(records(path))
    scores = summary["task_scores"]
    require(len(rows) == len({r["task_id"] for r in rows}) == summary["finished"] and
            set(expect) == set(scores) and {r["task_id"] for r in rows} == set(expect) - failed
            and all(v in (0, 1) for v in scores.values()), "Incomplete or duplicate score records")
    calls = verify_v12_inputs(path.parent)
    matched = sorted({tid.rsplit("_", 1)[0] for tid in expect}
                     - {tid.rsplit("_", 1)[0] for tid in failed})
    require(matched, "No matched scores")
    by_arm = {a:Counter() for a in ARMS}
    for r in rows:
        arm = expect[r["task_id"]]
        require(r["attempt"] == 0 and r["input"] == sources[r["task_id"]]
                and r["stats"]["model_id"] == plan["samplers"][arm]
                and r["stats"]["revision"] == plan["revision"], "Unexpected model or attempt")
        if r["task_id"].rsplit("_", 1)[0] in matched:
            by_arm[arm].update(diagnostics(r))
    passed = {a:{tid for tid in matched if scores[tid+"_"+a]} for a in ARMS}
    old, new = map(passed.get, ARMS)
    report = dict(matched=len(matched), failed=sorted(failed), verified_requests=calls,
                  diagnostics=by_arm, passed={a:sorted(p) for a,p in passed.items()},
                  v11_only=sorted(old-new), v12_only=sorted(new-old), both=sorted(old & new),
                  delta_percentage_points=round(100*(len(new)-len(old))/len(matched), 4))
    save(folder / "comparison.json", report)
    return report


def run(folder, official_path, models, client, workers):
    require(set(models) == set(ARMS) and len(set(models.values())) == 2, "Need two different samplers")
    env, plan = prepare(folder, official_path)
    try:
        plan.update(samplers=models, workers=workers)
        save(folder / "plan.json", plan)
        agents = {a:agent.make_solve(client, SimpleNamespace(model=models[a], base_url=agent.PYTRIO_BASE_URL,
                                                             **SETTINGS), env) for a in ARMS}
        start = time.monotonic()
        def solve(task):
            agents[plan["arms"][task.task_id]](task)
        summary = env.run(solve, workers=workers)
        summary["elapsed_seconds"] = round(time.monotonic() - start, 2)
        save(folder / "summary.json", summary)
    finally:
        env.topic.close()
    return compare(folder)
