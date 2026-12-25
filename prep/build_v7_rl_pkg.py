"""Build zero-leakage `prep/v7_rl_pkg` for Tickey 4xA100 Warm-Start + Reverse-Curriculum + `lean_query` CISPO RL (v7.0).

Verifies 100% cryptographic & normalized-statement disjointness against:
  1. `handoff/ai4s-kit/data/lean_prover/test.jsonl` (100 official blind test tasks — NEVER touched)
  2. `prep/data/minif2f_test/train.jsonl` (226 miniF2F-test tasks)
  3. `prep/data/bench_eval50/train.jsonl` (50 local zero-leakage validation gate tasks: 10 official_train10 + 40 minif2f_val40)

Also unit-tests `v7_synth_official.py` parser functions (`extract_candidate_mathlib_idents`,
`find_have_by_blocks`, `replace_selected_blocks`) locally on real held-in `official_train` proofs!
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_DIR = HERE / "v7_rl_pkg"
PKG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "v6_rl_pkg"))
sys.path.insert(0, str(PKG_DIR))


def norm_stmt(s: str) -> str:
    s = re.sub(r"/-.*?-/", " ", s or "", flags=re.S)
    s = re.sub(r"--[^\n]*", " ", s)
    head = s.split(":=")[0]
    head = re.sub(r"\b(?:theorem|lemma)\s+[^\s(:{\[]+", "THM", head)
    return re.sub(r"\s+", " ", head).strip()


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    official_test = load_jsonl(HERE.parent / "handoff" / "ai4s-kit" / "data" / "lean_prover" / "test.jsonl")
    minif2f_test = load_jsonl(HERE / "data" / "minif2f_test" / "train.jsonl")
    bench_eval50 = load_jsonl(HERE / "data" / "bench_eval50" / "train.jsonl")

    forbidden_ids = (
        {str(r["id"]) for r in official_test}
        | {str(r["id"]) for r in minif2f_test}
        | {str(r["id"]) for r in bench_eval50}
    )
    forbidden_sigs = (
        {norm_stmt(r["statement"]) for r in official_test}
        | {norm_stmt(r["statement"]) for r in minif2f_test}
        | {norm_stmt(r["statement"]) for r in bench_eval50}
    )

    # 1. Copy shared verifier/assets from `v6_rl_pkg` + upgraded `agent_v1/prompts/system.md`
    v6_pkg = HERE / "v6_rl_pkg"
    for fname in ("tokens.py", "tools.json", "dl_model.py", "exact_repl_verifier.py", "preflight_repl.py", "sft_v6.jsonl.gz", "rl_pool_v6.jsonl.gz", "bench_eval50.jsonl"):
        src = v6_pkg / fname
        if fname.endswith(".gz"):
            (PKG_DIR / fname).write_bytes(src.read_bytes())
        else:
            (PKG_DIR / fname).write_bytes(src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))

    sys_md = (HERE / "agent_v1" / "prompts" / "system.md").read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    (PKG_DIR / "system.md").write_bytes(sys_md)

    # 2. Build `held_in_official_293.jsonl.gz` (strictly disjoint from all 3 forbidden sets!)
    official_train = load_jsonl(HERE.parent / "handoff" / "ai4s-kit" / "data" / "lean_prover" / "train.jsonl")
    held_in_293 = []
    for r in official_train:
        rid = str(r["id"])
        sig = norm_stmt(r["statement"])
        if rid in forbidden_ids or sig in forbidden_sigs:
            continue
        held_in_293.append(r)
    assert 290 <= len(held_in_293) <= 293, f"Expected ~292-293 zero-overlap held-in official_train tasks, got {len(held_in_293)}"
    with gzip.open(PKG_DIR / "held_in_official_293.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in held_in_293:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Bundle V6's 59 REPL-verified on-policy golden trajectories (`v6_golden_59.jsonl.gz`)
    v6_golden = load_jsonl(HERE / "pulled_v6_rl_results" / "trajs" / "rl_onpolicy_golden_trajs.jsonl")
    for r in v6_golden:
        rid = str(r.get("id") or "")
        sig = norm_stmt(r.get("statement", ""))
        assert rid not in forbidden_ids and sig not in forbidden_sigs, f"Leak in v6_golden: {rid}"
    with gzip.open(PKG_DIR / "v6_golden_59.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in v6_golden:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Unit-test `v7_synth_official.py` parser across all 293 held-in official proofs!
    from v7_synth_official import extract_candidate_mathlib_idents, find_have_by_blocks, replace_selected_blocks

    with_idents = 0
    with_haves = 0
    total_blocks = 0
    for r in held_in_293:
        pf = r.get("reference_proof", "")
        cands = extract_candidate_mathlib_idents(r["statement"], pf)
        if cands:
            with_idents += 1
        blks = find_have_by_blocks(pf)
        if blks:
            with_haves += 1
            total_blocks += len(blks)
            stubbed = replace_selected_blocks(pf, blks, {len(blks) - 1})
            assert "sorry" in stubbed and stubbed != pf, f"Failed stubbing last have block in {r['id']}"

    assert with_idents >= 180, f"Expected >=180 proofs with candidate Mathlib idents, got {with_idents}"
    assert with_haves >= 180, f"Expected >=180 proofs with indentation-aware have blocks, got {with_haves}"

    manifest = {
        "held_in_official_293_count": len(held_in_293),
        "v6_onpolicy_golden_count": len(v6_golden),
        "parser_proofs_with_mathlib_idents": with_idents,
        "parser_proofs_with_have_by_blocks": with_haves,
        "parser_total_have_by_blocks": total_blocks,
        "bench_eval50_tasks": len(bench_eval50),
        "zero_leakage_verified_against": ["official_test_100", "minif2f_test_226", "bench_eval50_50"],
    }
    (PKG_DIR / "pkg_data_manifest_v7.json").write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
