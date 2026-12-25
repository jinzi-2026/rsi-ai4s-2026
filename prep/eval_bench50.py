"""Zero-leakage paired local validation runner on `prep/data/bench_eval50` (50 held-out tasks:
10 official `train.jsonl` + 40 `miniF2F-valid`).

Compares any PyTRiO `model_id` (`trio://.../sampler_weights/...`) using the exact contest
`prep/agent_v1/run.py` harness (`--mode train`, `--attempts 1`, `--soft-tool-budget 5`,
`--context-window 65536`, `--max-tokens 8192`) and writes a detailed JSON scorecard
(pass rate overall, on official_train10, on minif2f_val40, avg turns, avg tokens).

NOTE: Do NOT run with `--execute` while an official `--mode test` round is running locally
so the single local `repl_v436.exe` process is never contended.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

for _proxy_k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
    os.environ.pop(_proxy_k, None)
if not os.environ.get("PYTRIO_API_KEY"):
    _pytrio_cfg = Path.home() / ".pytrio" / "config.toml"
    if _pytrio_cfg.is_file():
        os.environ["PYTRIO_API_KEY"] = tomllib.loads(_pytrio_cfg.read_text(encoding="utf-8")).get("api_key", "")

HERE = Path(__file__).resolve().parent
EVAL50_DIR = HERE / "data" / "bench_eval50"
AGENT_RUN = HERE / "agent_v1" / "run.py"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="PyTRiO sampler URI (`trio://.../sampler_weights/...`)")
    ap.add_argument("--tag", required=True, help="Short model tag (e.g. sft_v4, sft_v5, cispo_v5)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--soft-tool-budget", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--execute", action="store_true", help="Actually run evaluation (only when no live test round uses local REPL)")
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in (EVAL50_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    split_by_id = {str(r["id"]): r.get("eval_split", "unknown") for r in rows}
    out_dir = HERE / "eval_outputs" / f"bench_eval50_{args.tag}"

    plan = {
        "tag": args.tag,
        "model": args.model,
        "eval_dir": str(EVAL50_DIR),
        "num_tasks": len(rows),
        "splits": {
            "official_train10": sum(1 for v in split_by_id.values() if v == "official_train10"),
            "minif2f_val40": sum(1 for v in split_by_id.values() if v == "minif2f_val40"),
        },
        "out_dir": str(out_dir),
        "execute": args.execute,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        print("Dry-run check OK. Pass `--execute` after `r_c9wmkwcav4` completes.", flush=True)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        "-X",
        "utf8",
        str(AGENT_RUN),
        "--mode",
        "train",
        "--data-dir",
        str(EVAL50_DIR),
        "--output-dir",
        str(out_dir),
        "--model",
        args.model,
        "--context-window",
        "65536",
        "--max-tokens",
        str(args.max_tokens),
        "--soft-tool-budget",
        str(args.soft_tool_budget),
        "--attempts",
        str(args.attempts),
        "--workers",
        str(args.workers),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, env=dict(os.environ), capture_output=True, text=True, encoding="utf-8", errors="replace")
    rc = proc.returncode
    summary_score = None
    summary_task_scores: dict[str, float] = {}
    if proc.stdout:
        m = proc.stdout.rfind("\n{")
        if m >= 0:
            try:
                parsed = json.loads(proc.stdout[m + 1 :])
                if isinstance(parsed.get("task_scores"), dict):
                    summary_task_scores = {str(k): float(v) for k, v in parsed["task_scores"].items()}
                    summary_score = float(parsed.get("score") or 0.0)
            except ValueError:
                pass
    trajs_files = sorted(out_dir.rglob("trajectories.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not trajs_files:
        raise RuntimeError(f"No trajectories.jsonl produced under {out_dir} (rc={rc})")

    trajs = [json.loads(ln) for ln in trajs_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task: dict[str, list[float]] = {}
    calls_list = []
    for tr in trajs:
        tid = str(tr.get("task_id", ""))
        proved = any(
            c.get("name") == "lean_check" and isinstance(c.get("output"), dict) and c["output"].get("status") == "proved"
            for c in (tr.get("official_tool_calls") or [])
        ) and bool((tr.get("submission") or {}).get("proof"))
        sc = summary_task_scores.get(tid, 1.0 if proved else 0.0)
        by_task.setdefault(tid, []).append(sc)
        calls_list.append(int((tr.get("stats") or {}).get("model_calls") or 0))

    total_score = summary_score if summary_score is not None else sum(sum(v) / len(v) for v in by_task.values())
    t10_score = sum(sum(v) / len(v) for k, v in by_task.items() if split_by_id.get(k) == "official_train10")
    v40_score = sum(sum(v) / len(v) for k, v in by_task.items() if split_by_id.get(k) == "minif2f_val40")

    report = {
        "tag": args.tag,
        "model": args.model,
        "rc": rc,
        "elapsed_seconds": round(time.time() - t0, 1),
        "tasks_evaluated": len(by_task),
        "overall_pass_pct": round(100.0 * total_score / max(1, len(rows)), 2),
        "projected_100task_contest_score": round(100.0 * total_score / max(1, len(rows)), 2),
        "official_train10_solved": round(t10_score, 3),
        "official_train10_pct": round(100.0 * t10_score / 10.0, 2),
        "minif2f_val40_solved": round(v40_score, 3),
        "minif2f_val40_pct": round(100.0 * v40_score / 40.0, 2),
        "avg_model_calls": round(sum(calls_list) / max(1, len(calls_list)), 2),
    }
    (out_dir / "scorecard.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SCORECARD:", json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
