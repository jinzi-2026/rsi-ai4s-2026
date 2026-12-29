"""Offline check of the actual Qwen tokenizer, V11/V12 assistant labels and PyTRiO batches."""

import argparse
from collections import Counter
import json
from pathlib import Path

from transformers import AutoTokenizer
from pytrio.client.training_batch import plan_training_batch
from pytrio.model.limits import TrainingLimits
from pytrio_sft_train import load_jsonl, row_tools, build_assistant_masked_datum
from build_v11 import OUT


def verify(tokenizer_dir, dataset=OUT):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    rows = load_jsonl(dataset / "train_sft.jsonl")
    tools = json.loads((dataset / "tools.json").read_text(encoding="utf-8"))
    active = Counter()
    data, lengths = [], []
    for r in rows:
        ms = r["messages"]
        menu = row_tools(r, tools)
        assert [i for i, m in enumerate(ms) if m["role"] == "assistant" and not m.get("skip_loss")] == [
            len(ms) - 1
        ]
        name = ms[-1]["tool_calls"][0]["function"]["name"]
        assert name in r["tool_names"]
        d = build_assistant_masked_datum(tokenizer, ms, menu, 8192)
        if d is None:
            raise ValueError(f"Sample dropped: {r['id']}")
        w = d.loss_fn_inputs["weights"].data
        tgt = d.loss_fn_inputs["target_tokens"].data
        label = tokenizer.decode([a for a, b in zip(tgt, w, strict=True) if b])
        assert label.count("<tool_call>") == 1 and "<tool_response>" not in label, r["id"]
        if not ms[-1].get("reasoning_content"):
            assert label.startswith("<tool_call>"), r["id"]
        assert f"<function={name}>" in label and label.endswith("</tool_call><|im_end|>\n"), r["id"]
        active[r["kind"]] += int(sum(w))
        data.append(d)
        lengths.append(len(w))
    for i in range(0, len(data), 4):
        plan = plan_training_batch(
            data[i : i + 4],
            loss_fn="cross_entropy",
            auto_shift=False,
            limits=TrainingLimits(max_seq_len=8192, max_batch_size=4, max_tokens_per_request=32768),
            tokenizer_vocab_size=len(tokenizer),
        )
        assert plan.totals.total_samples == len(data[i : i + 4])
    return {
        "rows": len(data),
        "steps": (len(data) + 3) // 4,
        "longest_input": max(lengths),
        "input_tokens": sum(lengths),
        "loss_tokens": dict(active),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer_dir", type=Path, help="Local Qwen3.5-4B tokenizer directory")
    parser.add_argument("--version", choices=("v11", "v12"), default="v11")
    args = parser.parse_args()
    print(json.dumps(verify(args.tokenizer_dir, OUT.parent / args.version), indent=2))
