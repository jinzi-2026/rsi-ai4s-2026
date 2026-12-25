#!/usr/bin/env python3
"""Mine stratified Hard-Mathlib Lean 4 proofs from local goedel_static_checked.

Strictly excludes ANY statement/id overlap with:
  - handoff/ai4s-kit/data/lean_prover/test.jsonl (100 blind test tasks)
  - prep/data/minif2f_test/train.jsonl (226 test tasks)
  - prep/data/bench_eval50/train.jsonl (50 eval tasks: train10 + val40)
  - prep/data/official_train_static/verified.jsonl (already held-in)

Targets the exact Mathlib domains under-represented in sft_v6:
  Polynomial, ZMod, Matrix, Nat.Prime, Complex., Continuous, calc,
  Finset, Set., induction, omega, Equiv, Fintype, sum, prod, long proofs.
"""
from __future__ import annotations

import gzip
import json
import os
import re
from collections import Counter

ROOT = r"D:\vibe math\rsi-ai4s-2026"
GOEDEL_PATH = os.path.join(ROOT, "prep", "data", "goedel_static_checked", "verified.jsonl")
OUT_DIR = os.path.join(ROOT, "prep", "v9_mathlib_distill_pkg")
OUT_GZ = os.path.join(OUT_DIR, "hard_goedel_candidates_v9.jsonl.gz")
MANIFEST = os.path.join(OUT_DIR, "hard_goedel_manifest_v9.json")

FORBIDDEN_PATHS = {
    "blind_test": os.path.join(ROOT, "handoff", "ai4s-kit", "data", "lean_prover", "test.jsonl"),
    "minif2f_test": os.path.join(ROOT, "prep", "data", "minif2f_test", "train.jsonl"),
    "bench_eval50": os.path.join(ROOT, "prep", "data", "bench_eval50", "train.jsonl"),
    "official_train": os.path.join(ROOT, "prep", "data", "official_train_static", "verified.jsonl"),
}

TARGET_N = 1800

WEIGHTS = [
    ("Polynomial", 10.0),
    ("ZMod", 10.0),
    ("Matrix", 8.0),
    ("Nat.Prime", 6.0),
    ("Continuous", 6.0),
    ("Differentiable", 6.0),
    ("HasDerivAt", 6.0),
    ("Filter", 6.0),
    ("Tendsto", 6.0),
    ("Measure", 6.0),
    ("Equiv", 5.0),
    ("Fintype", 5.0),
    ("calc", 5.0),
    ("Complex.", 4.5),
    ("Finset", 4.0),
    ("Set.", 4.0),
    ("induction", 3.5),
    ("omega", 2.5),
    ("sum ", 2.0),
    ("prod ", 2.0),
    ("aesop", 2.0),
]

BAD_TOKENS = ("sorry", "admit", "axiom ", "unsafe ", "implemented_by", "extern ")


def norm_stmt(s: str) -> str:
    if not s:
        return ""
    # Strip leading theorem/lemma name to catch renamed duplicates
    s = re.sub(r"\b(theorem|lemma)\s+[A-Za-z0-9_'.]+", r"\1 _", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def stmt_sig(s: str) -> str:
    # Extract everything after first ':' up to ':=' for body-level dedup
    ns = norm_stmt(s)
    m = re.search(r":\s*(.+?)(?::=|$)", ns)
    body = m.group(1).strip() if m else ns
    return re.sub(r"[^a-z0-9]", "", body)


def load_forbidden():
    forbidden_full = set()
    forbidden_sig = set()
    counts = {}
    for name, path in FORBIDDEN_PATHS.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing forbidden leakage check file: {path}")
        n = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                st = r.get("statement") or r.get("formal_statement") or r.get("problem") or ""
                if not st:
                    continue
                forbidden_full.add(norm_stmt(st))
                sig = stmt_sig(st)
                if len(sig) >= 16:
                    forbidden_sig.add(sig)
                n += 1
        counts[name] = n
    return forbidden_full, forbidden_sig, counts


def score_row(st: str, pf: str):
    txt = st + "\n" + pf
    score = 0.0
    tags = []
    for kw, w in WEIGHTS:
        if kw in txt:
            score += w
            tags.append(kw.strip())
    # Reward multi-step proof length gently (capped)
    plen = len(pf)
    if plen >= 1500:
        score += 3.0
    elif plen >= 900:
        score += 2.0
    elif plen >= 550:
        score += 1.0
    elif plen < 80:
        score -= 3.0
    # Slight reward for explicit intermediate `have ` steps
    n_have = pf.count("have ")
    if n_have >= 2:
        score += min(3.0, n_have * 0.7)
    return score, tags


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    forb_full, forb_sig, forb_counts = load_forbidden()
    print(f"Loaded forbidden sets: {forb_counts} | full={len(forb_full)} sig={len(forb_sig)}")

    # Also skip anything already in sft_v6 to maximize NEW knowledge
    sft_v6_path = os.path.join(ROOT, "prep", "v8_rl_pkg", "sft_v6.jsonl.gz")
    sft_v6_ids = set()
    if os.path.isfile(sft_v6_path):
        with gzip.open(sft_v6_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("id"):
                        sft_v6_ids.add(str(r["id"]))

    candidates = []
    dropped_leak = 0
    dropped_bad = 0
    dropped_dup = 0
    dropped_sft6 = 0
    seen_sig = set()

    with open(GOEDEL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("id", ""))
            st = (r.get("statement") or "").strip()
            pf = (r.get("reference_proof") or "").strip()
            if not st or not pf:
                dropped_bad += 1
                continue
            low_pf = pf.lower()
            if any(bt in low_pf for bt in BAD_TOKENS):
                dropped_bad += 1
                continue
            if rid in sft_v6_ids:
                dropped_sft6 += 1
                continue
            ns = norm_stmt(st)
            sig = stmt_sig(st)
            if ns in forb_full or (len(sig) >= 16 and sig in forb_sig):
                dropped_leak += 1
                continue
            if len(sig) >= 16 and sig in seen_sig:
                dropped_dup += 1
                continue
            seen_sig.add(sig)
            sc, tags = score_row(st, pf)
            if sc <= 0.0:
                continue
            candidates.append((sc, len(pf), {
                "id": rid,
                "statement": st,
                "statement_zh": (r.get("statement_zh") or "").strip(),
                "reference_proof": pf,
                "header": (r.get("header") or "import Mathlib").strip(),
                "tags": tags,
                "score": round(sc, 2),
                "source": "goedel_hard_mathlib_v9",
            }))

    # Sort descending by score, then proof length (with deterministic tie-break on id)
    candidates.sort(key=lambda x: (-x[0], -x[1], x[2]["id"]))

    # Stratified cap on `omega`-only rows so rare domains always fill first
    selected = []
    kw_counts = Counter()
    for sc, plen, obj in candidates:
        if len(selected) >= TARGET_N:
            break
        tags = obj["tags"]
        # Prevent pure-omega flooding beyond 350 if other rich tags are absent
        if tags == ["omega"] and kw_counts["__pure_omega__"] >= 350:
            continue
        if tags == ["omega"]:
            kw_counts["__pure_omega__"] += 1
        selected.append(obj)
        for t in tags:
            kw_counts[t] += 1

    # Write gzipped jsonl
    with gzip.open(OUT_GZ, "wt", encoding="utf-8") as gf:
        for obj in selected:
            gf.write(json.dumps(obj, ensure_ascii=False) + "\n")

    plens = sorted(len(x["reference_proof"]) for x in selected)
    manifest = {
        "total_candidates_scored": len(candidates),
        "selected": len(selected),
        "dropped_leak": dropped_leak,
        "dropped_bad": dropped_bad,
        "dropped_dup": dropped_dup,
        "dropped_already_in_sft_v6": dropped_sft6,
        "forbidden_counts": forb_counts,
        "proof_len_avg": round(sum(plens) / max(1, len(plens)), 1),
        "proof_len_median": plens[len(plens) // 2] if plens else 0,
        "proof_len_p90": plens[int(len(plens) * 0.9)] if plens else 0,
        "tag_counts": dict(kw_counts.most_common()),
        "out_gz_bytes": os.path.getsize(OUT_GZ),
    }
    with open(MANIFEST, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
