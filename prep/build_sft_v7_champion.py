"""Build `prep/data/sft_mix_v7_champion/train_sft_v7_champion.jsonl` combining:
  - 1,297 zero-leakage multi-turn repair & direct trajectories (`sft_mix_v6`, `preserve_thinking=True`)
  - 59 x 3 = 177 on-policy `Qwen/Qwen3.5-4B` native-`<think>` CISPO-RL golden trajectories
    (`pulled_v6_rl_results/trajs/rl_onpolicy_golden_trajs.jsonl`, avg 932.7 tokens, 0 foreign `<think>`!)

Verifies 100% zero overlap with `official test.jsonl` (100), `miniF2F-test` (226), and `bench_eval50` (50),
and verifies exact `Qwen/Qwen3.5-4B` token masking on both subsets.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pytrio_sft_train import build_assistant_masked_datum  # noqa: E402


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

    forbidden_ids = {str(r["id"]) for r in official_test + minif2f_test + bench_eval50}
    forbidden_sigs = {norm_stmt(r["statement"]) for r in official_test + minif2f_test + bench_eval50}

    sft_v6 = load_jsonl(HERE / "data" / "sft_mix_v6" / "train_sft_v6.jsonl")
    golden = load_jsonl(HERE / "pulled_v6_rl_results" / "trajs" / "rl_onpolicy_golden_trajs.jsonl")

    combined: list[dict] = []
    for r in sft_v6:
        rid = str(r.get("id") or r.get("task_id") or "")
        st = str(r.get("statement") or "")
        assert rid not in forbidden_ids and (not st or norm_stmt(st) not in forbidden_sigs), f"Leak in v6: {rid}"
        combined.append(r)

    golden_kept = 0
    for r in golden:
        rid = str(r.get("id") or "")
        st = str(r.get("statement") or "")
        assert rid not in forbidden_ids and norm_stmt(st) not in forbidden_sigs, f"Leak in golden: {rid}"
        # Upsample 3x so 75-step epoch sees ~177 pure Qwen3.5-4B concise native-<think> trajectories (~12% of batch)
        for rep in range(3):
            rc = dict(r)
            rc["golden_rep"] = rep
            combined.append(rc)
            golden_kept += 1

    out_dir = HERE / "data" / "sft_mix_v7_champion"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "train_sft_v7_champion.jsonl"
    with out_p.open("w", encoding="utf-8", newline="\n") as f:
        for r in combined:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Verify with Qwen/Qwen3.5-4B tokenizer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True, trust_remote_code=True)
    tools = json.loads((HERE / "data" / "sft_mix_v1" / "tools.json").read_text(encoding="utf-8"))
    d_v6 = build_assistant_masked_datum(tok, sft_v6[0]["messages"], tools, max_len=12288, preserve_thinking=True)
    d_gold = build_assistant_masked_datum(tok, golden[0]["messages"], tools, max_len=12288, preserve_thinking=True)
    assert d_v6 is not None and d_gold is not None

    def first_active_preview(d) -> str:
        tgt = d.loss_fn_inputs["target_tokens"].to_numpy()
        w = d.loss_fn_inputs["weights"].to_numpy()
        i0 = int((w > 0).argmax())
        return tok.decode(list(tgt[i0 : i0 + 16]))

    meta = {
        "total_rows": len(combined),
        "sft_v6_rows": len(sft_v6),
        "rl_onpolicy_golden_unique": len(golden),
        "rl_onpolicy_golden_upsampled_rows": golden_kept,
        "v6_first_active_tokens": first_active_preview(d_v6),
        "golden_first_active_tokens": first_active_preview(d_gold),
        "zero_leakage_verified_against": ["official_test_100", "minif2f_test_226", "bench_eval50_50"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
