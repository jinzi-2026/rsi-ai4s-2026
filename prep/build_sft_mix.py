"""Build 100%-SDK-verified OpenAI function-calling SFT datasets for lean_prover.

Fixes two silent data bugs caught by auditing rsijudge.topics.lean_prover.lean:
  1. Uses `textwrap.dedent(raw_proof).strip("\\r\\n")` on raw `sft_goedel.jsonl` instead
     of `.strip()`, preserving multi-line relative indentation when `L.Spliced` adds 2 spaces.
  2. Filters EVERY proof with the exact official `L.proof_problem(proof, allow_sorry=False)`
     (catching character literals `'x'`, forbidden command/exec tokens, unclosed comments, etc.)
     and excludes all miniF2F valid/test overlaps.
  3. Migrates deprecated Mathlib lemma names (`div_le_div_iff` -> `div_le_div_iff₀`, etc.)
     in Goedel proofs while leaving official `train.jsonl` (303 rows) untouched.

STRICT DATA ISOLATION: Never reads or touches official `test.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import textwrap
from collections import Counter
from pathlib import Path

from rsijudge.topics.lean_prover import lean as L

from build_toolcall_sft import SYSTEM_PROMPT_PATH, build_direct_trajectory, export_tool_schemas
from convert_datasets import GOEDEL_SFT, body_key, normalize_statement

RENAMES = [
    ("div_le_div_iff", "div_le_div_iff₀"),
    ("le_div_iff", "le_div_iff₀"),
    ("div_le_iff", "div_le_iff₀"),
    ("div_lt_iff", "div_lt_iff₀"),
    ("lt_div_iff", "lt_div_iff₀"),
]
RENAME_RES = [(re.compile(r"\b" + re.escape(old) + r"(?![₀_a-zA-Z0-9])"), new, old) for old, new in RENAMES]


def migrate_mathlib_436(proof: str, stats: Counter) -> str:
    out = proof
    for rx, new, old in RENAME_RES:
        out, n = rx.subn(new, out)
        if n:
            stats[f"{old}->{new}"] += n
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_minif2f_exclude_keys(prep_data_dir: Path) -> set[str]:
    exclude: set[str] = set()
    for split in ("minif2f_test", "minif2f_valid"):
        p = prep_data_dir / split / "train.jsonl"
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    exclude.add(body_key(json.loads(ln)["statement"]))
    return exclude


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default=r"d:\vibe math\rsi-ai4s-2026\handoff\ai4s-kit\data\lean_prover\train.jsonl")
    ap.add_argument("--raw-goedel", default=str(GOEDEL_SFT))
    ap.add_argument("--out-dir", default=r"d:\vibe math\rsi-ai4s-2026\prep\data\sft_mix_v2")
    ap.add_argument("--goedel-n", type=int, default=2000)
    ap.add_argument("--official-repeat", type=int, default=2)
    ap.add_argument("--max-proof-chars", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_data_dir = Path(__file__).resolve().parent / "data"

    # 1. Official train.jsonl (303 rows — verify every single one passes L.proof_problem)
    official_rows = [json.loads(ln) for ln in Path(args.official).read_text(encoding="utf-8").splitlines() if ln.strip()]
    official_trajs = []
    for r in official_rows:
        prob = L.proof_problem(r["reference_proof"], allow_sorry=False)
        if prob is not None:
            raise ValueError(f"Official {r['id']} failed L.proof_problem: {prob}")
        if not L.theorem_name(r["statement"]):
            raise ValueError(f"Official {r['id']} missing theorem_name")
        r2 = dict(r, source="official_train")
        official_trajs.append(build_direct_trajectory(r2, system_prompt, rng))

    p_off = out_dir / "train_official_only.jsonl"
    with p_off.open("w", encoding="utf-8", newline="\n") as f:
        for t in official_trajs:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # 2. Raw Goedel SFT — proper textwrap.dedent + L.proof_problem + miniF2F overlap exclusion
    exclude_keys = load_minif2f_exclude_keys(prep_data_dir)
    # Also exclude any theorem body identical to official train.jsonl so we don't duplicate with worse proofs
    official_keys = {body_key(r["statement"]) for r in official_rows}

    reject_reasons: Counter = Counter()
    rename_stats: Counter = Counter()
    seen: set[str] = set()
    goedel_candidates: list[dict] = []

    with Path(args.raw_goedel).open("r", encoding="utf-8") as f:
        for idx, ln in enumerate(f):
            if not ln.strip():
                continue
            raw = json.loads(ln)
            stmt = normalize_statement(raw.get("statement") or "")
            if stmt is None or not L.theorem_name(stmt):
                reject_reasons["bad_statement"] += 1
                continue
            # CRITICAL: textwrap.dedent preserves relative indentation across all lines!
            proof = textwrap.dedent(raw.get("proof") or "").strip("\r\n").rstrip()
            if not proof.strip():
                reject_reasons["empty_proof"] += 1
                continue
            if len(proof) > args.max_proof_chars:
                reject_reasons["too_long"] += 1
                continue
            bkey = body_key(stmt)
            if bkey in exclude_keys:
                reject_reasons["minif2f_overlap"] += 1
                continue
            if bkey in official_keys:
                reject_reasons["official_train_overlap"] += 1
                continue
            dedup_key = stmt + "\n" + proof
            if dedup_key in seen:
                reject_reasons["duplicate"] += 1
                continue
            seen.add(dedup_key)

            proof_norm = migrate_mathlib_436(proof, rename_stats)
            prob = L.proof_problem(proof_norm, allow_sorry=False)
            if prob is not None:
                reject_reasons[f"proof_problem:{prob}"] += 1
                continue

            goedel_candidates.append(
                {
                    "id": f"goedel_{idx:05d}",
                    "statement": stmt,
                    "statement_zh": "",
                    "reference_proof": proof_norm,
                    "source": "goedel_dedent_436norm",
                }
            )

    rng.shuffle(goedel_candidates)
    chosen_goedel = goedel_candidates[: args.goedel_n]
    goedel_trajs = [build_direct_trajectory(r, system_prompt, rng) for r in chosen_goedel]

    # 3. Combine: official x repeat + chosen Goedel
    mix = []
    for _ in range(args.official_repeat):
        mix.extend(official_trajs)
    mix.extend(goedel_trajs)
    rng.shuffle(mix)

    p_mix = out_dir / "train_mix_2k.jsonl"
    with p_mix.open("w", encoding="utf-8", newline="\n") as f:
        for t in mix:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    p_tools = out_dir / "tools.json"
    tools = export_tool_schemas(prep_data_dir / "minif2f_test", p_tools)

    manifest = {
        "official_count": len(official_trajs),
        "official_repeat": args.official_repeat,
        "goedel_clean_pool": len(goedel_candidates),
        "goedel_sampled": len(goedel_trajs),
        "max_proof_chars": args.max_proof_chars,
        "mix_total": len(mix),
        "seed": args.seed,
        "tools_count": len(tools),
        "goedel_reject_reasons": dict(reject_reasons.most_common()),
        "mathlib_436_renames_applied_in_goedel_pool": dict(rename_stats),
        "files": {
            p_off.name: sha256_file(p_off),
            p_mix.name: sha256_file(p_mix),
            p_tools.name: sha256_file(p_tools),
        },
        "test_jsonl_touched": False,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
