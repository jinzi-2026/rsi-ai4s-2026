"""Build curated, zero-leakage SFT v5 dataset (`prep/data/sft_mix_v5/train_sft_v5.jsonl`)
and CISPO RL frontier problem set (`prep/data/sft_mix_v5/rl_candidates_v5.jsonl`)
from the 3xA100 distilled trajectories (`sft_v5_merged.jsonl.gz`) + clean official v4 repairs.

Strict compliance & quality gates:
  1. Asserts ZERO ID and ZERO normalized-statement overlap with `prep/data/bench_eval50/train.jsonl`.
  2. Never touches `test.jsonl` or `minif2f_test`.
  3. Prioritizes:
     - Multi-turn real compiler error-repair trajectories (`*_teacher_repair_t2`, `*_teacher_repair_t3`)
     - Teacher-rationalized `<think>` subgoal/error repairs on `official_train` (`*_teacher_guided_repair`)
     - High-value `<think>` direct proofs on `official_train` and `minif2f_valid`
     - Stratified `<think>` direct/repair proofs on curated multi-`have` Goedel theorems
  4. Caps per-theorem duplicates (`<= 3` trajectories per theorem: max 2 multi-turn + 1 direct)
     and keeps total training tokens compact (~1.5M–2.5M tokens) for ultra-cost-efficient PyTRiO SFT!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL50_PATH = HERE / "data" / "bench_eval50" / "train.jsonl"
TOOLS_PATH = HERE / "data" / "sft_mix_v1" / "tools.json"
OUT_DIR = HERE / "data" / "sft_mix_v5"


def norm_sig(stmt: str) -> str:
    s = re.sub(r"/-.*?-/", " ", stmt or "", flags=re.S)
    s = re.sub(r"--[^\n]*", " ", s)
    head = s.split(":=", 1)[0]
    head = re.sub(r"^\s*(?:theorem|lemma)\s+[^\s(:{\[]+", "", head.strip())
    return re.sub(r"\s+", " ", head).strip()


def extract_stmt_from_user_msg(content: str) -> str:
    m = re.search(r"```lean\s*\n(.*?)```", content or "", flags=re.S)
    return m.group(1).strip() if m else ""


def base_problem_key(rec: dict) -> str:
    msgs = rec.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            st = extract_stmt_from_user_msg(m.get("content", ""))
            if st:
                return norm_sig(st)
    return str(rec.get("id", ""))


def has_real_think(rec: dict) -> bool:
    for m in rec.get("messages") or []:
        if m.get("role") == "assistant" and (m.get("reasoning_content") or "").strip():
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distilled-gz", required=True, help="Path to pulled sft_v5_merged.jsonl.gz")
    ap.add_argument("--rl-hard-jsonl", default="", help="Optional pulled rl_hard_candidates.jsonl")
    ap.add_argument("--max-goedel-direct", type=int, default=450, help="Cap Goedel 1-turn direct proofs to avoid overfitting/overspend")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    eval50 = [json.loads(ln) for ln in EVAL50_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    holdout_ids = {str(r["id"]) for r in eval50}
    holdout_sigs = {norm_sig(r["statement"]) for r in eval50}

    gz_p = Path(args.distilled_gz)
    raw_rows = []
    if gz_p.suffix == ".gz":
        with gzip.open(gz_p, "rt", encoding="utf-8") as gf:
            for ln in gf:
                if ln.strip():
                    raw_rows.append(json.loads(ln))
    else:
        for ln in gz_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                raw_rows.append(json.loads(ln))

    # Filter & group by theorem signature
    by_sig_multiturn: dict[str, list[dict]] = defaultdict(list)
    by_sig_direct: dict[str, list[dict]] = defaultdict(list)
    skipped_holdout = 0
    seen_hash = set()

    for r in raw_rows:
        sig = base_problem_key(r)
        rid = str(r.get("id", ""))
        if sig in holdout_sigs or any(hid in rid for hid in holdout_ids):
            skipped_holdout += 1
            continue
        if not has_real_think(r):
            continue
        # Deduplicate exact assistant tool-call sequences
        ast_blob = json.dumps(
            [(m.get("tool_calls"), (m.get("reasoning_content") or "")[:120]) for m in r["messages"] if m.get("role") == "assistant"],
            ensure_ascii=False,
        )
        h = hashlib.sha256((sig + "||" + ast_blob).encode("utf-8")).hexdigest()
        if h in seen_hash:
            continue
        seen_hash.add(h)
        nt = int(r.get("num_turns") or 1)
        if nt >= 2 or "repair" in str(r.get("source", "")):
            by_sig_multiturn[sig].append(r)
        else:
            by_sig_direct[sig].append(r)

    selected: list[dict] = []
    # 1. Keep up to 2 multi-turn repair / guided subgoal trajectories per theorem (highest training value!)
    for sig, items in by_sig_multiturn.items():
        rng.shuffle(items)
        # Prefer genuine multi-turn blind repair first, then guided subgoal repair
        items.sort(key=lambda x: (0 if "teacher_repair" in str(x.get("source", "")) else 1, len(json.dumps(x, ensure_ascii=False))))
        selected.extend(items[:2])

    # 2. Keep up to 2 direct `<think>` trajectories on official_train & minif2f_valid, and stratified cap on goedel_curated
    goedel_direct_pool = []
    for sig, items in by_sig_direct.items():
        items.sort(key=lambda x: len(json.dumps(x, ensure_ascii=False)))
        src = str(items[0].get("source", ""))
        if src.startswith(("official_train", "minif2f_valid")):
            cap = 1 if sig in by_sig_multiturn else 2
            selected.extend(items[:cap])
        else:
            if sig not in by_sig_multiturn:
                goedel_direct_pool.append(items[0])

    rng.shuffle(goedel_direct_pool)
    selected.extend(goedel_direct_pool[: args.max_goedel_direct])
    rng.shuffle(selected)

    # Final strict holdout & token check
    for r in selected:
        assert base_problem_key(r) not in holdout_sigs, "Holdout signature leaked into SFT v5!"

    out_sft = OUT_DIR / "train_sft_v5.jsonl"
    with out_sft.open("w", encoding="utf-8", newline="\n") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build RL hard frontier problem set (problems solved on turn 2/3 or partial pass rate, zero holdout overlap)
    rl_seen = set()
    rl_rows = []
    if args.rl_hard_jsonl and Path(args.rl_hard_jsonl).is_file():
        for ln in Path(args.rl_hard_jsonl).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            item = json.loads(ln)
            sig = norm_sig(item["statement"])
            if sig in holdout_sigs or str(item.get("id")) in holdout_ids or sig in rl_seen:
                continue
            rl_seen.add(sig)
            rl_rows.append(item)

    out_rl = OUT_DIR / "rl_candidates_v5.jsonl"
    with out_rl.open("w", encoding="utf-8", newline="\n") as f:
        for r in rl_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    src_counts = dict(Counter(str(r.get("source", "unknown")) for r in selected))
    turn_counts = dict(Counter(int(r.get("num_turns") or 1) for r in selected))
    est_chars = sum(len(json.dumps(r["messages"], ensure_ascii=False)) for r in selected)
    summary = {
        "raw_distilled_count": len(raw_rows),
        "skipped_holdout": skipped_holdout,
        "selected_sft_v5_count": len(selected),
        "by_source": src_counts,
        "by_turns": turn_counts,
        "est_total_tokens_1epoch": int(est_chars / 2.4),
        "rl_candidates_count": len(rl_rows),
        "zero_eval50_overlap_verified": True,
        "out_sft_jsonl": str(out_sft),
        "out_rl_jsonl": str(out_rl),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
