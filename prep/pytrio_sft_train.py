"""PyTRiO LoRA SFT Trainer for rsi-ai4s-2026 (lean_prover) with SwanLab logging.

SAFE BY DEFAULT: Pass `--run` to actually call PyTRiO and spend credits.
Without `--run`, runs a local `--dry-run` showing sample counts, char/token estimates,
step counts, and sanity checks with ZERO network calls and ZERO billing.

Usage (dry-run, free):
  python -X utf8 pytrio_sft_train.py `
      --data data/sft_mix_v1/train_mix_2k.jsonl `
      --tools data/sft_mix_v1/tools.json

Usage (real training on PyTRiO — consumes PyTRiO credits):
  python -X utf8 pytrio_sft_train.py `
      --run `
      --model "Qwen/Qwen3.5-4B:peft:256k" `
      --data data/sft_mix_v1/train_mix_2k.jsonl `
      --tools data/sft_mix_v1/tools.json `
      --rank 24 --lr 1e-4 --batch-size 4 --epochs 1 `
      --save-name "lean-prover-sft-v1"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import tomllib
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3.5-4B:peft:256k"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def render_fallback_text(messages: list[dict], tools: list[dict]) -> tuple[str, str]:
    """Simple fallback split for dry-run char/token estimation."""
    prefix = json.dumps(tools, ensure_ascii=False)
    prompt_parts = []
    resp_parts = []
    for m in messages:
        role = m.get("role", "")
        if role == "assistant":
            resp_parts.append(json.dumps(m, ensure_ascii=False))
        else:
            prompt_parts.append(json.dumps(m, ensure_ascii=False))
    return prefix + "\n".join(prompt_parts), "\n".join(resp_parts)


def _normalize_messages_for_template(messages: list[dict]) -> list[dict]:
    """Qwen3.5 Jinja chat_template expects tool_call function.arguments to be a dict."""
    out = []
    for m in messages:
        mc = dict(m)
        mc.pop("skip_loss", None)
        if mc.get("tool_calls"):
            new_tcs = []
            for tc in mc["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
                new_tcs.append({**tc, "function": fn})
            mc["tool_calls"] = new_tcs
        out.append(mc)
    return out


def _template_ids(tokenizer, messages: list[dict], tools: list[dict], add_generation_prompt: bool) -> list[int]:
    """Extract raw list[int] across both transformers 4.x (list) and 5.x (BatchEncoding)."""
    res = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if hasattr(res, "keys") and "input_ids" in res:
        return list(res["input_ids"])
    return list(res)


def build_assistant_masked_datum(
    tokenizer,
    messages: list[dict],
    tools: list[dict],
    max_len: int,
    preserve_thinking: bool = True,
):
    """Build (input_ids, target_ids, weights) with loss computed ONLY on assistant turns.

    When `preserve_thinking=True` and an assistant turn has no `reasoning_content`,
    we zero-mask the template-injected empty `</think>\\n\\n` prefix (up to `<tool_call>`)
    so SFT never teaches Qwen3.5-4B to immediately close `<think></think>` with 0 reasoning tokens.
    We also skip trailing post-submit chatter turns that are never executed in `run.py`.
    """
    import pytrio
    import numpy as np

    msgs = _normalize_messages_for_template(messages)
    # Trim any trailing post-submit assistant text message (run.py breaks immediately on submit)
    if (
        len(msgs) >= 2
        and msgs[-1].get("role") == "assistant"
        and not msgs[-1].get("tool_calls")
        and msgs[-2].get("role") == "tool"
        and msgs[-2].get("name") == "submit"
    ):
        msgs = msgs[:-1]

    full_ids = _template_ids(tokenizer, msgs, tools, add_generation_prompt=False)
    if len(full_ids) > max_len:
        return None

    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    tool_call_id = tokenizer.convert_tokens_to_ids("<tool_call>")

    skip_flags = [bool(m.get("skip_loss")) for m in messages[: len(msgs)]]
    # Compute assistant-only token mask by prefix length diffs
    weights = [0.0] * len(full_ids)
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant" or skip_flags[i]:
            continue
        prev_ids = _template_ids(tokenizer, msgs[:i], tools, add_generation_prompt=True)
        cur_ids = _template_ids(tokenizer, msgs[: i + 1], tools, add_generation_prompt=False)
        start = min(len(prev_ids), len(full_ids))
        end = min(len(cur_ids), len(full_ids))
        has_real_reasoning = bool((m.get("reasoning_content") or "").strip())
        if preserve_thinking and not has_real_reasoning and start < end:
            # Advance `start` past `</think>` and whitespace directly to `<tool_call>` (or first content token)
            if isinstance(tool_call_id, int) and tool_call_id in full_ids[start : min(end, start + 8)]:
                rel = full_ids[start : min(end, start + 8)].index(tool_call_id)
                start = start + rel
            elif isinstance(think_end_id, int) and full_ids[start] == think_end_id:
                start += 1
                while start < end and not tokenizer.decode([full_ids[start]]).strip():
                    start += 1
        for j in range(start, end):
            weights[j] = 1.0

    # Shifted causal LM format (auto_shift=False)
    inp = full_ids[:-1]
    tgt = full_ids[1:]
    w = weights[1:]
    if sum(w) <= 0:
        return None

    return pytrio.Datum(
        model_input=pytrio.types.ModelInput.from_ints(inp),
        loss_fn_inputs={
            "target_tokens": pytrio.types.TensorData.from_numpy(np.array(tgt, dtype=np.int64)),
            "weights": pytrio.types.TensorData.from_numpy(np.array(w, dtype=np.float32)),
        },
    )


def row_tools(row, tools):
    names = row.get("tool_names")
    if names is None:
        return tools
    offered = [t for t in tools if t["function"]["name"] in names]
    if not offered or {t["function"]["name"] for t in offered} != set(names):
        raise ValueError(f"Bad tool menu in {row.get('id')}")
    return offered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="OpenAI tool-call SFT JSONL")
    ap.add_argument("--tools", required=True, help="tools.json exported from rsijudge Env")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=0.0, help="If >0, apply cosine LR decay from --lr down to --min-lr across total_steps")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="Cap total optimizer steps (0 = full epochs)")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--save-name", default="lean-prover-sft-v1")
    ap.add_argument("--save-state", action="store_true", help="Also save full TrainingClient state for CISPO RL resume")
    ap.add_argument("--out-meta", default="", help="Optional JSON path to write sampler_uri, state_uri, and swanlab_url")
    ap.add_argument("--swanlab-project", default="rsi-ai4s-2026-lean")
    ap.add_argument("--no-swanlab", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run", action="store_true", help="Actually execute on PyTRiO (spends credits)")
    args = ap.parse_args()

    rows = load_jsonl(Path(args.data))
    tools = json.loads(Path(args.tools).read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    # Local sanity & rough token estimate
    est_tokens = []
    sources: dict[str, int] = {}
    for r in rows:
        src = r.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
        p_txt, r_txt = render_fallback_text(r["messages"], row_tools(r, tools))
        est_tokens.append((len(p_txt) + len(r_txt)) // 2.3)

    total_est_toks = int(sum(est_tokens)) * args.epochs
    steps_per_epoch = math.ceil(len(rows) / args.batch_size)
    total_steps = min(args.max_steps, steps_per_epoch * args.epochs) if args.max_steps else steps_per_epoch * args.epochs

    summary = {
        "mode": "RUN" if args.run else "DRY_RUN (0 credits spent)",
        "model": args.model,
        "data": args.data,
        "num_rows": len(rows),
        "sources": sources,
        "tools_count": len(tools),
        "rank": args.rank,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "total_steps": total_steps,
        "est_avg_tokens_per_sample": round(sum(est_tokens) / max(1, len(est_tokens)), 1),
        "est_total_tokens_over_run": total_est_toks,
        "save_name": args.save_name,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.run:
        print("\nDry-run OK. Re-run with `--run` when ready to spend PyTRiO credits.")
        return 0

    if not os.environ.get("PYTRIO_API_KEY"):
        cfg = Path.home() / ".pytrio" / "config.toml"
        if cfg.is_file():
            os.environ["PYTRIO_API_KEY"] = tomllib.loads(cfg.read_text(encoding="utf-8")).get("api_key", "")
    import pytrio

    swan = None
    if not args.no_swanlab:
        import swanlab
        swan = swanlab.init(project=args.swanlab_project, experiment_name=args.save_name, config=summary)

    svc = pytrio.ServiceClient()
    tc = svc.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        display_name=args.save_name,
        description=f"rsi-ai4s-2026 lean_prover SFT ({len(rows)} rows, {total_steps} steps)",
    )
    tokenizer = tc.get_tokenizer()
    step = 0
    t0 = time.time()
    last_mid_sampler_uri = ""
    checkpoints = []
    interrupted = False
    try:
        for ep in range(args.epochs):
            rng.shuffle(rows)
            for start in range(0, len(rows), args.batch_size):
                if args.max_steps and step >= args.max_steps:
                    break
                batch_rows = rows[start : start + args.batch_size]
                batch = []
                for r in batch_rows:
                    d = build_assistant_masked_datum(tokenizer, r["messages"], row_tools(r, tools), args.max_len)
                    if d is not None:
                        batch.append(d)
                    elif "tool_names" in r:
                        raise ValueError(f"No supervised tokens or sample too long: {r['id']}")
                if not batch:
                    continue

                cur_lr = args.lr
                if args.min_lr > 0.0 and total_steps > 1:
                    prog = min(1.0, step / float(total_steps - 1))
                    cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                step_adam = pytrio.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)
                fb_fut = tc.forward_backward(batch, loss_fn="cross_entropy", auto_shift=False)
                opt_fut = tc.optim_step(step_adam)
                fb = fb_fut.result()
                opt_fut.result()
                step += 1

                loss_mean = float(fb.metrics.get("loss_mean", 0.0))
                loss_sum = float(fb.metrics.get("loss_sum", 0.0))
                tok_cnt = int(fb.metrics.get("token_count", 0))
                print(
                    f"[step {step}/{total_steps}] ep={ep+1} bs={len(batch)} "
                    f"loss_mean={loss_mean:.4f} tokens={tok_cnt} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
                if swan is not None:
                    swan.log(
                        {
                            "train/loss": loss_mean,
                            "train/loss_mean": loss_mean,
                            "train/loss_sum": loss_sum,
                            "train/token_count": tok_cnt,
                            "train/batch_size": len(batch),
                            "train/epoch": ep + 1,
                        },
                        step=step,
                    )

                if args.save_every and step % args.save_every == 0 and step < total_steps:
                    ckpt_name = f"{args.save_name}-step{step}"
                    if args.save_state:
                        tc.save_state(ckpt_name, overwrite=True).result()
                    s_mid = tc.save_weights_for_sampler(ckpt_name).result()
                    last_mid_sampler_uri = getattr(s_mid, "path", str(s_mid))
                    checkpoints.append({"step": step, "sampler_uri": last_mid_sampler_uri})
                    print(f"Saved mid sampler checkpoint: {ckpt_name} -> {last_mid_sampler_uri}", flush=True)
    except Exception as exc:
        interrupted = True
        print(f"[WARN] Training loop interrupted at step {step}/{total_steps}: {type(exc).__name__}: {exc}", flush=True)
        if step < max(15, total_steps // 2):
            raise
        print(f"[RECOVERY] Step {step} >= {max(15, total_steps // 2)}; attempting final sampler save...", flush=True)
        time.sleep(3.0)

    if step == 0:
        raise RuntimeError("No optimizer steps completed")
    state_res = None
    sampler_step = step
    if args.save_state:
        state_res = tc.save_state(args.save_name, overwrite=True).result()
        print("STATE CHECKPOINT:", state_res, flush=True)
    try:
        sampler_res = tc.save_weights_for_sampler(args.save_name).result()
        final_sampler_uri = getattr(sampler_res, "path", str(sampler_res))
        print("SAMPLER CHECKPOINT:", sampler_res, flush=True)
    except Exception as save_exc:
        if not last_mid_sampler_uri:
            raise
        final_sampler_uri = last_mid_sampler_uri
        sampler_step = checkpoints[-1]["step"]
        print(f"[RECOVERY] Using last mid sampler checkpoint due to {save_exc}: {final_sampler_uri}", flush=True)
    swan_url = ""
    if swan is not None:
        swan_url = str(getattr(getattr(swan, "public", None), "cloud", None) and getattr(swan.public.cloud, "experiment_url", "") or "")
        swan.finish()
    if args.out_meta:
        meta_out = {
            "save_name": args.save_name,
            "base_model": args.model,
            "sampler_uri": final_sampler_uri,
            "state_uri": getattr(state_res, "path", str(state_res)) if state_res is not None else "",
            "swanlab_url": swan_url,
            "steps_completed": step,
            "sampler_step": sampler_step,
            "interrupted": interrupted,
            "checkpoints": checkpoints,
            "elapsed_seconds": round(time.time() - t0, 1),
        }
        Path(args.out_meta).write_text(json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE META:", args.out_meta, flush=True)
    if interrupted or sampler_step != step:
        print("Recovered a partial checkpoint. Check metadata before evaluation.", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
