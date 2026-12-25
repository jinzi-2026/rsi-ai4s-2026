"""Read-only audit of the AI4S 2026 lean_prover round. Does not rebuild records."""

import argparse
import json
from collections import Counter
from pathlib import Path

from rsijudge.trajectory import validate_trajectories


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def diagnostics(row):
    """Aggregate attempt-level indicators without exporting prompts or proofs."""
    stats = Counter()
    verified = set()
    queries = set()
    for call in row["official_tool_calls"]:
        name = call["name"]
        stats[name] += 1
        if name not in ("lean_check", "lean_query"):
            continue
        raw = call["arguments"]
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            continue
        if not isinstance(args, dict):
            continue
        if name == "lean_query" and isinstance(args.get("code"), str):
            query = args["code"].strip()
            stats["repeat_queries"] += query in queries
            queries.add(query)
        if name == "lean_check" and call["output"].get("status") == "proved":
            verified.add(args["proof"])
    sent = (row.get("submission") or {}).get("proof")
    stats["checked_proved"] = int(bool(verified))
    stats["proved_not_copied"] = int(bool(verified) and sent not in verified)
    stats["empty"] = int(not (sent and sent.strip()))
    stats["query_only"] = int(stats["lean_query"] > 0 and not stats["lean_check"])
    for k in ("model_calls", "truncated_replies", "context_overflow"):
        stats[k] = int(row["stats"].get(k, 0))
    return stats


def audit(folder):
    folder = Path(folder)
    path = folder / "trajectories.jsonl"
    expected = {(f"test_{i:03}", j) for i in range(1, 101) for j in range(8)}
    errors = validate_trajectories(path, expected=len(expected))
    counts = Counter()
    metrics = Counter()
    meta = None
    for n, row in enumerate(records(path), 1):
        key = row["task_id"], row["attempt"]
        counts[key] += 1
        metrics.update(diagnostics(row))
        if (
            row["topic"] != "lean_prover"
            or row["round_id"] != folder.name
            or type(key[1]) is not int
            or row.get("submitted") is not True
        ):
            errors.append(f"Row {n}: unexpected topic, round, attempt or submitted flag")
        if not any(m.get("role") == "assistant" for m in row["messages"]):
            errors.append(f"Row {n}: no assistant message")
        current = {k: row.get(k) for k in ("versions", "meta")}
        if meta is None:
            meta = current
        elif meta != current:
            errors.append(f"Row {n}: changed configuration or versions")
    missing = expected - counts.keys()
    pending = folder / "unconfirmed.jsonl"
    candidates = set()
    if pending.exists():
        candidates = {
            (r.get("task_id"), r.get("attempt")) for r in records(pending) if r.get("round_id") == folder.name
        }

    def labels(keys):
        return sorted(f"{t}#{a}" for t, a in keys)

    result = {
        "count": sum(counts.values()),
        "diagnostics": dict(metrics),
        "missing": labels(missing),
        "pending_missing": labels(missing & candidates),
        "unexpected": labels(counts.keys() - expected),
        "duplicates": labels(k for k, v in counts.items() if v > 1),
        "errors": errors[:20],
    }
    result["ok"] = not (missing or result["unexpected"] or result["duplicates"] or errors)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round_dir", type=Path)
    result = audit(parser.parse_args().round_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ok"] else 1)
