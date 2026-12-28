"""Offline comparison from two completed, matched train-mode runs. No model access."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from check_round import records, verify_v12_inputs
from eval_bench50 import read_summary, scorecard


def load_arm(output, split, expected):
    card = json.loads((output / "scorecard.json").read_text(encoding="utf8"))
    if card["agent"] != expected or hashlib.sha256(split.read_bytes()).hexdigest() != card["split_sha256"]:
        raise ValueError("Wrong agent or question set")
    (trace,) = output.glob("lean_prover/train-*/trajectories.jsonl")
    raw = read_summary((output / "summary.log").read_text(encoding="utf8"))
    rows = list(records(split))
    if not all(r["id"].startswith("train_") for r in rows):
        raise ValueError("The comparison accepts training problems only")
    questions = {r["id"]: r["statement"] for r in rows}
    verified = scorecard(rows, card["attempts"], raw, trace)
    if verified["task_scores"] != card["task_scores"]:
        raise ValueError("Card disagrees with the original SDK output")
    calls = []
    for rec in records(trace):
        if rec["input"]["statement"] != questions[rec["task_id"]]:
            raise ValueError("Trajectory statement mismatch")
        calls.append(rec["stats"]["model_calls"])
    totals = verified["counts"]
    if expected == "v12" and verify_v12_inputs(trace.parent) != sum(calls):
        raise ValueError("Actual request logs are incomplete")
    checked = totals.get("lean_check", 0)
    repeated = totals.get("repeat_checks", 0)
    return card, {
        "successes": verified["verified_successes"], "attempts": len(calls),
        "pass_pct": verified["overall_pass_pct"], "model_calls": sum(calls),
        "median_model_calls": median(calls), "lean_checks": checked, "repeat_checks": repeated,
        "repeat_pct": round(100*repeated/checked, 2) if checked else None,
        "distinct_checks": totals.get("distinct_checks", 0),
        "invalid_checks": totals.get("invalid_checks", 0),
        "malformed_check_json": totals.get("malformed_check_json", 0),
        "empty": totals.get("empty", 0), "truncations": totals.get("truncated_replies", 0),
        "proved_not_copied": totals.get("proved_not_copied", 0),
        "elapsed_seconds": card["elapsed_seconds"],
    }


def compare(before, after, split):
    a, ma = load_arm(before, split, "v11")
    b, mb = load_arm(after, split, "v12")
    for field in ("model", "split_sha256", "attempts", "max_tokens", "context_window", "tool_budget"):
        if a[field] != b[field]:
            raise ValueError(f"Incompatible {field}")
    ds = [b["task_scores"][k] - v for k, v in a["task_scores"].items()]
    return {
        "questions": len(ds), "attempts_per_task": a["attempts"],
        "split_sha256": a["split_sha256"], "tool_budget": a["tool_budget"],
        "max_tokens": a["max_tokens"], "context_window": a["context_window"],
        "v11": ma, "v12": mb, "delta_pp": round(100*sum(ds)/len(ds), 3),
        "better": sum(d > 0 for d in ds), "worse": sum(d < 0 for d in ds),
        "same": sum(d == 0 for d in ds),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--split", type=Path,
                    default=Path(__file__).resolve().parent / "data/v11/smoke12/train.jsonl")
    args = ap.parse_args()
    print(json.dumps(compare(args.before, args.after, args.split), indent=2))
