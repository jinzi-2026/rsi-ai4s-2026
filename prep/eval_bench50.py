"""Paired train-only runs. Only score complete, fresh runs using SDK task_scores."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from collections import Counter

from rsijudge.trajectory import validate_trajectories
from check_round import diagnostics, verify_v12_inputs

HERE = Path(__file__).resolve().parent
EVAL50_DIR = HERE / "data" / "bench_eval50"


def scorecard(rows, attempts, summary, trajectory):
    ids = {str(r["id"]) for r in rows}
    expected = {(tid, k) for tid in ids for k in range(attempts)}
    if not rows or len(ids) != len(rows) or attempts < 1:
        raise ValueError("Invalid validation split or attempts")
    scores = summary.get("task_scores", {})
    if (
        summary.get("failed") != 0
        or summary.get("finished") != len(expected)
        or summary.get("total") != len(expected)
        or set(scores) != ids
    ):
        raise ValueError("Missing or incomplete SDK task_scores, refusing to estimate a score")
    if any(
        not 0 <= v <= 1 or not math.isclose(v * attempts, round(v * attempts), abs_tol=1e-6)
        for v in scores.values()
    ):
        raise ValueError("Invalid SDK per-task score")
    errors = validate_trajectories(trajectory, expected=len(expected))
    if errors:
        raise ValueError(errors[:3])
    counters = Counter()
    with trajectory.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["round_id"] is not None or row["topic"] != "lean_prover" or row.get("error"):
                raise ValueError("Expected successful training-mode records only")
            expected.remove((row["task_id"], row["attempt"]))
            counters.update(diagnostics(row))
    if expected:
        raise ValueError("Missing attempts")
    splits = {}
    for row in rows:
        splits.setdefault(row.get("eval_split", "train"), []).append(scores[str(row["id"])])
    return {
        "tasks": len(rows),
        "attempts": attempts,
        "task_scores": scores,
        "verified_successes": round(sum(scores.values()) * attempts),
        "overall_pass_pct": round(100 * sum(scores.values()) / len(rows), 3),
        "split_pass_pct": {k: round(100 * sum(v) / len(v), 3) for k, v in splits.items()},
        "counts": dict(counters),
    }


def read_summary(stdout):
    # The SDK may print progress before the summary, or no progress at all.
    for i, char in enumerate(stdout):
        if char == "{" and (not i or stdout[i - 1] == "\n"):
            try:
                obj = json.loads(stdout[i:])
            except ValueError:
                continue
            if isinstance(obj, dict) and "task_scores" in obj:
                return obj
    raise ValueError("No complete SDK score summary in stdout")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--agent", choices=["v1", "v11", "v12"], default="v1")
    ap.add_argument("--data-dir", type=Path, default=EVAL50_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--soft-tool-budget", type=int, default=9)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--context-window", type=int, default=131072)
    ap.add_argument("--compare", type=Path, help="Baseline scorecard.json on the same split")
    ap.add_argument("--execute", action="store_true", help="Spend inference credits on train-mode evaluation")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.tag) or not 0 <= args.soft_tool_budget <= 30:
        ap.error("Invalid tag or tool budget")
    if args.attempts < 1 or args.workers < 1 or not 0 < args.max_tokens < args.context_window <= 131072:
        ap.error("Invalid worker count, attempts or context settings")
    data = args.data_dir.resolve()
    path = data / "train.jsonl"
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf8").splitlines() if ln.strip()]
    if (
        not rows
        or len({r["id"] for r in rows}) != len(rows)
        or any(str(r["id"]).lower().startswith("test_") for r in rows)
    ):
        ap.error("Need unique training questions")
    out = HERE / "eval_outputs" / args.tag
    plan = {
        "agent": args.agent,
        "model": args.model,
        "attempts": args.attempts,
        "max_tokens": args.max_tokens,
        "context_window": args.context_window,
        "tool_budget": args.soft_tool_budget,
        "tasks": len(rows),
        "out": str(out),
        "split_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    print(json.dumps(plan, indent=2), flush=True)
    baseline = None
    if args.compare:
        baseline = json.loads(args.compare.read_text(encoding="utf8"))
        if any(plan[k] != baseline[k] for k in ("model", "split_sha256", "attempts", "max_tokens",
                                                "context_window", "tool_budget")):
            ap.error("Incompatible reference scorecard")
        if set(baseline["task_scores"]) != {str(r["id"]) for r in rows}:
            ap.error("Reference task IDs do not match this split")
    if not args.execute:
        return
    if not os.environ.get("PYTRIO_API_KEY"):
        ap.error("Set PYTRIO_API_KEY for --execute")
    env = os.environ.copy()
    ws = Path(env.get("RSIJUDGE_LEAN_WORKSPACE") or data / "workspace")
    if (
        not (ws / "lean-toolchain").is_file()
        or (ws / "lean-toolchain").read_text().strip() != "leanprover/lean4:v4.36.0"
    ):
        ap.error("Set RSIJUDGE_LEAN_WORKSPACE to the official prepared Lean 4.36.0 workspace")
    env["RSIJUDGE_LEAN_WORKSPACE"] = str(ws.resolve())
    out.mkdir(parents=True, exist_ok=False)
    cmd = [
        sys.executable,
        "-u",
        "-X",
        "utf8",
        str(HERE / f"agent_{args.agent}" / "run.py"),
        "--mode",
        "train",
        "--data-dir",
        str(data),
        "--output-dir",
        str(out),
        "--model",
        args.model,
        "--context-window",
        str(args.context_window),
        "--max-tokens",
        str(args.max_tokens),
        "--soft-tool-budget",
        str(args.soft_tool_budget),
        "--attempts",
        str(args.attempts),
        "--workers",
        str(args.workers),
    ]
    start = time.monotonic()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True, encoding="utf8")
    (out / "summary.log").write_text(proc.stdout, encoding="utf8")
    proc.check_returncode()
    (trajectory,) = out.glob("lean_prover/train-*/trajectories.jsonl")
    report = {
        **plan,
        **scorecard(rows, args.attempts, read_summary(proc.stdout), trajectory),
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    if args.agent == "v12":
        report["verified_model_inputs"] = verify_v12_inputs(trajectory.parent)
    if baseline:
        diffs = [s - baseline["task_scores"][k] for k, s in report["task_scores"].items()]
        report["paired"] = {
            "delta_pp": round(100 * sum(diffs) / len(diffs), 3),
            "improved_tasks": sum(v > 0 for v in diffs),
            "worse_tasks": sum(v < 0 for v in diffs),
        }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (out / "scorecard.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
