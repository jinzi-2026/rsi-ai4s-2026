"""Core Qwen/Qwen3.5-4B Text-Only LoRA + Warm-Start Adapter Loader + Prefix-Curriculum Wave-Batched CISPO/SFT Engine (v7.0).

Upgrades over v6.2 (verified against POSTMORTEM §14 & topics/lean_prover.md):
  1. `init_adapter_dir` warm-start in `load_qwen35_text_lora`: loads V6 champion `cispo_gen2`
     (`best_adapter/adapter_model.safetensors`) directly into `Qwen3_5ForCausalLM` LoRA `r=24` and
     returns `(peft_model, tokenizer, warm_info)` with `lora_b_norm` so Preflight #0 enforces
     `lora_b_norm > 0.1` (mathematically impossible for fresh zero-initialized `lora_B`!).
  2. Multi-turn `prefix_messages` support in `rollout_problems_wave_batched`: enables Reverse-Curriculum
     RL (`Tier 1 / Tier 2` real-REPL `sorry`-skeleton prefix states with `active_mask=False` on prefix,
     100% identical chat template to contest inference, verified by Preflight #2c `< 0.05` logprob parity).
     Strictly exports `golden_records` ONLY on pure from-scratch (`Tier 3`, empty prefix) proofs!
  3. Adaptive `max_gpu_batch` safety cap (`<= 14` whenever `max_total_seq_len > 11500`) preventing the
     Stage-3 `B=34 x 13,312` KV prefill OOM, plus non-compressive V7 reward (no harsh length penalty on
     already-sweet-spot `<think>`, explicit tie-breaker credit for verified `have` subgoals & `lean_query`).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from exact_repl_verifier import ExactReplPool, proof_problem

QWEN35_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
XML_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_]+)>\s*(.*?)\s*</function>", re.S)
XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_]+)>\n?(.*?)\n?</parameter>", re.S)
HAVE_COUNT_RE = re.compile(r"\bhave\s+[A-Za-z0-9_']+\s*(?::|:=)")

REMINDER_TEXT = (
    "请把你的策略或查询放进工具调用里：用 `lean_check` 检查证明策略（只写 `:= by` 之后的内容），"
    "或用 `lean_query` 查引理。"
)
TRUNCATED_REMINDER_TEXT = (
    "上一条回复因超出单次输出上限被截断，工具调用没有发出。请显著缩短 `<think>` 中的思考篇幅，"
    "直接给出简洁策略（复杂目标可先用 `have ... := by sorry` 搭骨架）并立即调用 `lean_check` 或 `lean_query`。"
)


def compute_lora_norms(peft_model) -> dict[str, float]:
    trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    a_norm = sum(float(p.detach().float().norm().item()) for n, p in trainable if "lora_A" in n)
    b_norm = sum(float(p.detach().float().norm().item()) for n, p in trainable if "lora_B" in n)
    return {
        "trainable_tensors": float(len(trainable)),
        "lora_a_norm_sum": round(a_norm, 4),
        "lora_b_norm_sum": round(b_norm, 4),
    }


def load_qwen35_text_lora(
    model_dir: str,
    device: str = "cuda:0",
    rank: int = 24,
    init_adapter_dir: str | None = None,
):
    from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    try:
        cond = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="sdpa",
        )
    except TypeError:
        cond = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="sdpa",
        )

    text_cfg = cond.config.text_config
    with torch.device("meta"):
        causal = Qwen3_5ForCausalLM(text_cfg)
    causal.model = cond.model.language_model
    causal.lm_head = cond.lm_head
    causal.generation_config = cond.generation_config
    del cond
    torch.cuda.empty_cache()
    assert not any(p.is_meta for p in causal.parameters()), "Unexpected meta parameter in Qwen3_5ForCausalLM"
    assert not any(b.is_meta for b in causal.buffers()), "Unexpected meta buffer in Qwen3_5ForCausalLM"

    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        target_modules=list(QWEN35_LORA_TARGETS),
        bias="none",
        task_type="CAUSAL_LM",
    )
    warm_loaded = False
    warm_method = "fresh_init"
    if init_adapter_dir and (Path(init_adapter_dir) / "adapter_model.safetensors").is_file():
        peft_model = PeftModel.from_pretrained(causal, str(init_adapter_dir), is_trainable=True)
        warm_loaded = True
        warm_method = "PeftModel.from_pretrained"
    else:
        peft_model = get_peft_model(causal, peft_cfg)

    peft_model.enable_input_require_grads()
    norms = compute_lora_norms(peft_model)
    peft_model._warm_info = {"warm_loaded": warm_loaded, "warm_method": warm_method, **norms}  # type: ignore[attr-defined]
    return peft_model, tok


def get_lora_state_cpu(peft_model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in peft_model.named_parameters() if v.requires_grad}


def save_lora_atomic(peft_model, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.pt")
    torch.save(get_lora_state_cpu(peft_model), tmp)
    os.replace(tmp, p)


def load_lora_into(peft_model, path_or_state: str | Path | dict[str, torch.Tensor], device: str) -> int:
    st = torch.load(path_or_state, map_location="cpu", weights_only=True) if not isinstance(path_or_state, dict) else path_or_state
    matched = 0
    with torch.no_grad():
        for k, v in peft_model.named_parameters():
            if k in st:
                v.copy_(st[k].to(device=device, dtype=v.dtype))
                matched += 1
    assert matched == len(st) and matched > 0, f"load_lora_into key mismatch: matched={matched} vs saved={len(st)}"
    return matched


def normalize_messages_for_template(messages: list[dict]) -> list[dict]:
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


def template_ids(tokenizer, messages: list[dict], tools: list[dict], add_generation_prompt: bool) -> list[int]:
    norm = normalize_messages_for_template(messages)
    res = tokenizer.apply_chat_template(
        norm,
        tools=tools,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    if hasattr(res, "keys") and "input_ids" in res:
        return list(res["input_ids"])
    return list(res)


def build_sft_masked_sample(
    tokenizer,
    messages: list[dict],
    tools: list[dict],
    max_len: int = 10240,
    preserve_thinking: bool = True,
) -> dict[str, Any] | None:
    msgs = normalize_messages_for_template(messages)
    if (
        len(msgs) >= 2
        and msgs[-1].get("role") == "assistant"
        and not msgs[-1].get("tool_calls")
        and msgs[-2].get("role") == "tool"
        and msgs[-2].get("name") == "submit"
    ):
        msgs = msgs[:-1]

    full_ids = template_ids(tokenizer, msgs, tools, add_generation_prompt=False)
    if len(full_ids) < 4 or len(full_ids) > max_len:
        return None

    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    tool_call_id = tokenizer.convert_tokens_to_ids("<tool_call>")
    skip_flags = [bool(m.get("skip_loss")) for m in messages[: len(msgs)]]
    active = [False] * len(full_ids)

    for i, m in enumerate(msgs):
        if m.get("role") != "assistant" or skip_flags[i]:
            continue
        prev_ids = template_ids(tokenizer, msgs[:i], tools, add_generation_prompt=True)
        cur_ids = template_ids(tokenizer, msgs[: i + 1], tools, add_generation_prompt=False)
        start = min(len(prev_ids), len(full_ids))
        end = min(len(cur_ids), len(full_ids))
        has_real_reasoning = bool((m.get("reasoning_content") or "").strip())
        if preserve_thinking and not has_real_reasoning and start < end:
            if isinstance(tool_call_id, int) and tool_call_id in full_ids[start : min(end, start + 8)]:
                start = start + full_ids[start : min(end, start + 8)].index(tool_call_id)
            elif isinstance(think_end_id, int) and full_ids[start] == think_end_id:
                start += 1
                while start < end and not tokenizer.decode([full_ids[start]]).strip():
                    start += 1
        for j in range(start, end):
            active[j] = True

    if sum(1 for x in active[1:] if x) <= 0:
        return None
    return {"full_ids": full_ids, "active_mask": active}


def compute_active_token_logps(
    peft_model,
    full_ids: list[int],
    active_mask: list[bool],
    device: str = "cuda:0",
    chunk_size: int = 512,
) -> torch.Tensor:
    inp_t = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    tgt_all = torch.tensor(full_ids[1:], dtype=torch.long, device=device)
    mask_t = torch.tensor(active_mask[1:], dtype=torch.bool, device=device)
    act_idx = torch.nonzero(mask_t, as_tuple=False).squeeze(-1)
    if act_idx.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=device)

    text_backbone = peft_model.base_model.model.model
    need_grad = torch.is_grad_enabled()
    if need_grad:
        text_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        out = text_backbone(input_ids=inp_t, use_cache=False)
        h_act = out.last_hidden_state[0].index_select(0, act_idx)
        tgt_act = tgt_all.index_select(0, act_idx)

        lm_head = peft_model.get_output_embeddings()
        w32 = lm_head.weight.float()
        b32 = lm_head.bias.float() if lm_head.bias is not None else None

        chunks = []
        n_act = int(act_idx.numel())
        for st in range(0, n_act, chunk_size):
            ed = min(n_act, st + chunk_size)
            logits32 = F.linear(h_act[st:ed].float(), w32, b32)
            lp = F.log_softmax(logits32, dim=-1).gather(-1, tgt_act[st:ed].unsqueeze(-1)).squeeze(-1)
            chunks.append(lp)
        return torch.cat(chunks, dim=0)
    finally:
        if need_grad:
            text_backbone.gradient_checkpointing_disable()


def _sample_top_p(logits32: torch.Tensor, temperature: float, top_p: float) -> tuple[torch.Tensor, torch.Tensor]:
    exact_lprobs = F.log_softmax(logits32, dim=-1)
    if temperature <= 1e-5:
        nid = logits32.argmax(dim=-1, keepdim=True)
        lp = exact_lprobs.gather(-1, nid).squeeze(-1)
        return nid, lp

    scaled = logits32 / temperature
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(sorted_probs, num_samples=1)
        nid = sorted_idx.gather(-1, pick)
    else:
        nid = torch.multinomial(probs, num_samples=1)
    lp = exact_lprobs.gather(-1, nid).squeeze(-1)
    return nid, lp


@torch.no_grad()
def generate_left_padded_batch(
    peft_model,
    tokenizer,
    prompt_ids_list: list[list[int]],
    max_new_tokens: int,
    temperature: float = 0.65,
    top_p: float = 0.95,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Left-padded `[B, S_max]` prefill + `[B, 1]` cached O(1)-DeltaNet/KV decode across arbitrary prompts."""
    if not prompt_ids_list:
        return []
    peft_model.eval()
    text_backbone = peft_model.base_model.model.model
    lm_head = peft_model.get_output_embeddings()
    w32 = lm_head.weight.float()
    b32 = lm_head.bias.float() if lm_head.bias is not None else None

    stop_ids = {int(tokenizer.eos_token_id)}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            stop_ids.add(int(tid))
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_fill_id = int(tokenizer.eos_token_id)

    bsz = len(prompt_ids_list)
    s_max = max(len(p) for p in prompt_ids_list)
    min_len = min(len(p) for p in prompt_ids_list)
    has_padding = min_len < s_max

    inp = torch.full((bsz, s_max), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, s_max), dtype=torch.long, device=device)
    for b, p in enumerate(prompt_ids_list):
        plen = len(p)
        inp[b, s_max - plen :] = torch.tensor(p, dtype=torch.long, device=device)
        attn_mask[b, s_max - plen :] = 1

    if has_padding:
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)
        cur_pos = pos_ids[:, -1:]
        out = text_backbone(input_ids=inp, attention_mask=attn_mask, position_ids=pos_ids, use_cache=True)
    else:
        cur_pos = torch.full((bsz, 1), s_max - 1, dtype=torch.long, device=device)
        out = text_backbone(input_ids=inp, use_cache=True)

    cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
    next_logits = F.linear(out.last_hidden_state[:, -1, :].float(), w32, b32)

    gen_ids: list[list[int]] = [[] for _ in range(bsz)]
    gen_lps: list[list[float]] = [[] for _ in range(bsz)]
    done = [False] * bsz
    ones_col = torch.ones((bsz, 1), dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        nid, lp = _sample_top_p(next_logits, temperature=temperature, top_p=top_p)
        nid_cpu = nid.squeeze(-1).tolist()
        lp_cpu = lp.tolist()
        feed_ids = []
        for b in range(bsz):
            if done[b]:
                feed_ids.append(eos_fill_id)
                continue
            t_int = int(nid_cpu[b])
            gen_ids[b].append(t_int)
            gen_lps[b].append(float(lp_cpu[b]))
            if t_int in stop_ids:
                done[b] = True
                feed_ids.append(eos_fill_id)
            else:
                feed_ids.append(t_int)
        if all(done):
            break

        step_inp = torch.tensor(feed_ids, dtype=torch.long, device=device).unsqueeze(-1)
        if has_padding:
            attn_mask = torch.cat([attn_mask, ones_col], dim=-1)
            cur_pos = cur_pos + 1
            step_out = text_backbone(
                input_ids=step_inp,
                attention_mask=attn_mask,
                position_ids=cur_pos,
                cache=cache,
                use_cache=True,
            )
        else:
            step_out = text_backbone(input_ids=step_inp, cache=cache, use_cache=True)
        cache = getattr(step_out, "cache", None) or getattr(step_out, "past_key_values", None)
        next_logits = F.linear(step_out.last_hidden_state[:, -1, :].float(), w32, b32)

    del cache, out, inp, attn_mask
    results = []
    for b in range(bsz):
        ids_b = gen_ids[b]
        truncated_b = (not done[b]) and (len(ids_b) >= max_new_tokens)
        clean_ids = ids_b[:-1] if (ids_b and ids_b[-1] in stop_ids) else ids_b
        txt = tokenizer.decode(clean_ids, skip_special_tokens=False)
        results.append({"ids": ids_b, "logps": gen_lps[b], "text": txt, "truncated": truncated_b})
    return results


def parse_qwen_response(raw_text: str) -> tuple[str, str, tuple[str, dict] | None]:
    txt = raw_text or ""
    if "</think>" in txt:
        reasoning, rest = txt.split("</think>", 1)
        reasoning = reasoning.strip()
        rest = rest.strip()
    else:
        reasoning = txt.strip()
        rest = ""

    tc_parsed = None
    m = TOOL_CALL_RE.search(rest or txt)
    if m:
        inner = m.group(1).strip()
        xm = XML_FUNC_RE.search(inner)
        if xm:
            fname = xm.group(1).strip()
            params = {pm.group(1).strip(): pm.group(2) for pm in XML_PARAM_RE.finditer(xm.group(2))}
            if fname:
                tc_parsed = (fname, params)
        else:
            try:
                obj = json.loads(inner)
                name = str(obj.get("name", ""))
                args = obj.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                if name and isinstance(args, dict):
                    tc_parsed = (name, args)
            except Exception:
                tc_parsed = None

    content_clean = TOOL_CALL_RE.sub("", rest).strip() if rest else ""
    return reasoning, content_clean, tc_parsed


def format_user_prompt(stmt: str, stmt_zh: str = "") -> str:
    zh = (stmt_zh or "").strip() or "（无中文题面）"
    return f"题目：{zh}\n\nLean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{stmt}\n```"


def effective_gpu_batch_cap(requested_batch: int, max_total_seq_len: int) -> int:
    """Adaptive VRAM batch guard (fixes V6 Stage-3 `B=34 x 13,312` KV prefill OOM; 50 trajs/GPU -> 4x13)."""
    if max_total_seq_len > 11500:
        return min(requested_batch, 13)
    if max_total_seq_len > 10500:
        return min(requested_batch, 26)
    return min(requested_batch, 32)


def rollout_problems_wave_batched(
    peft_model,
    tokenizer,
    repl_pool: ExactReplPool,
    system_prompt: str,
    tools_all: list[dict],
    problems: list[dict[str, Any]],
    group_size: int,
    max_turns: int,
    max_gen_tokens: int,
    temperature: float,
    device: str = "cuda:0",
    mode: str = "rl",
    max_total_seq_len: int = 11264,
    max_gpu_batch: int = 28,
    worker_tag: str = "W0",
) -> list[dict[str, Any]]:
    """Run `len(problems) x group_size` multi-turn trajectories (including Reverse-Curriculum prefix states)."""
    if not problems:
        return []
    safe_batch = effective_gpu_batch_cap(max_gpu_batch, max_total_seq_len)
    tools_check_only = [t for t in tools_all if t.get("function", {}).get("name") != "submit"]

    slots: list[dict[str, Any]] = []
    for p_idx, prob in enumerate(problems):
        stmt = prob["statement"]
        stmt_zh = prob.get("statement_zh", "")
        prefix_msgs = list(prob.get("prefix_messages") or [])
        has_prefix = len(prefix_msgs) > 0
        base_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
        ] + prefix_msgs
        p0_ids = template_ids(tokenizer, base_msgs, tools_check_only, add_generation_prompt=True)
        for g_idx in range(group_size):
            slots.append(
                {
                    "p_idx": p_idx,
                    "g_idx": g_idx,
                    "prob": prob,
                    "has_prefix": has_prefix,
                    "tier": int(prob.get("curriculum_tier", 3)),
                    "stmt": stmt,
                    "stmt_zh": stmt_zh,
                    "full_ids": list(p0_ids),
                    "active_mask": [False] * len(p0_ids),
                    "old_logps": [],
                    "oai_msgs": [dict(m) for m in base_msgs],
                    "proved": False,
                    "proved_proof": "",
                    "has_goals": False,
                    "max_verified_haves": 0,
                    "lean_check_calls": 0,
                    "used_lean_query": 0,
                    "informative_lean_query": 0,
                    "valid_tool_calls": 0,
                    "truncated_turns": 0,
                    "turns_used": 0,
                    "reminders_used": 0,
                    "active": True,
                }
            )

    n_subwaves = math.ceil(len(slots) / safe_batch)
    for sw_idx, st in enumerate(range(0, len(slots), safe_batch), 1):
        sw_slots = slots[st : st + safe_batch]
        for turn in range(1, max_turns + 1):
            live = [s for s in sw_slots if s["active"] and len(s["full_ids"]) < max_total_seq_len - 1024]
            if not live:
                break
            t_turn = time.time()
            min_rem = min(max_total_seq_len - len(s["full_ids"]) for s in live)
            step_budget = max(768, min(max_gen_tokens, min_rem))
            gens = generate_left_padded_batch(
                peft_model=peft_model,
                tokenizer=tokenizer,
                prompt_ids_list=[s["full_ids"] for s in live],
                max_new_tokens=step_budget,
                temperature=temperature,
                top_p=0.95,
                device=device,
            )

            repl_jobs: list[tuple[dict[str, Any], str, str, str, dict[str, Any]]] = []
            for s, gen in zip(live, gens):
                s["turns_used"] = turn
                g_ids = gen["ids"]
                g_lps = gen["logps"]
                if not g_ids:
                    s["active"] = False
                    continue
                s["full_ids"].extend(g_ids)
                s["active_mask"].extend([True] * len(g_ids))
                s["old_logps"].extend(g_lps)
                if gen["truncated"]:
                    s["truncated_turns"] += 1

                reasoning, content_clean, tc_parsed = parse_qwen_response(gen["text"])
                call_id = f"call_t{turn}_g{s['g_idx']}"
                if tc_parsed is None:
                    asst_m: dict[str, Any] = {
                        "role": "assistant",
                        "content": content_clean or ("(output truncated)" if gen["truncated"] else "(no output)"),
                    }
                    if reasoning:
                        asst_m["reasoning_content"] = reasoning
                    s["oai_msgs"].append(asst_m)
                    if mode == "eval" and s["reminders_used"] < 1 and turn < max_turns and len(s["full_ids"]) < max_total_seq_len - 1536:
                        s["reminders_used"] += 1
                        rem = TRUNCATED_REMINDER_TEXT if gen["truncated"] else REMINDER_TEXT
                        s["oai_msgs"].append({"role": "user", "content": rem})
                        end_pfx = "<|im_end|>" if gen["truncated"] else ""
                        rem_txt = f"{end_pfx}\n<|im_start|>user\n{rem}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                        rem_ids = tokenizer.encode(rem_txt, add_special_tokens=False)
                        s["full_ids"].extend(rem_ids)
                        s["active_mask"].extend([False] * len(rem_ids))
                    else:
                        s["active"] = False
                    continue

                fname, fargs = tc_parsed
                asst_m = {
                    "role": "assistant",
                    "content": content_clean,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": fname, "arguments": json.dumps(fargs, ensure_ascii=False)},
                        }
                    ],
                }
                if reasoning:
                    asst_m["reasoning_content"] = reasoning
                s["oai_msgs"].append(asst_m)

                if fname == "lean_check" and isinstance(fargs.get("proof"), str):
                    s["valid_tool_calls"] += 1
                    s["lean_check_calls"] += 1
                    repl_jobs.append((s, call_id, "lean_check", fargs["proof"], gen))
                elif fname == "lean_query" and isinstance(fargs.get("code"), str):
                    s["valid_tool_calls"] += 1
                    s["used_lean_query"] += 1
                    repl_jobs.append((s, call_id, "lean_query", fargs["code"], gen))
                else:
                    s["active"] = False

            if repl_jobs:
                def _run_repl_job(jb):
                    sl, cid, fn, arg_str, gn = jb
                    if fn == "lean_check":
                        return sl, cid, fn, arg_str, gn, repl_pool.lean_check(sl["stmt"], arg_str, allow_sorry=True)
                    return sl, cid, fn, arg_str, gn, repl_pool.lean_query(arg_str)

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    repl_outs = list(ex.map(_run_repl_job, repl_jobs))

                for s, call_id, fn, arg_str, gen, tool_res in repl_outs:
                    s["oai_msgs"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": fn,
                            "content": json.dumps(tool_res, ensure_ascii=False),
                        }
                    )
                    if fn == "lean_check":
                        if tool_res.get("status") == "proved" and not proof_problem(arg_str, allow_sorry=False):
                            s["proved"] = True
                            s["proved_proof"] = arg_str
                            s["active"] = False
                            continue
                        if tool_res.get("status") == "incomplete" and tool_res.get("goals"):
                            s["has_goals"] = True
                            nh = len(HAVE_COUNT_RE.findall(arg_str))
                            if nh > s["max_verified_haves"]:
                                s["max_verified_haves"] = nh
                    elif fn == "lean_query":
                        q_msgs = tool_res.get("messages", [])
                        if q_msgs and not any(m.get("severity") == "error" for m in q_msgs):
                            s["informative_lean_query"] += 1

                    if turn >= max_turns or len(s["full_ids"]) >= max_total_seq_len - 1536:
                        s["active"] = False
                        continue

                    end_pfx = "<|im_end|>" if gen["truncated"] else ""
                    tool_resp_txt = (
                        f"{end_pfx}\n<|im_start|>user\n<tool_response>\n{json.dumps(tool_res, ensure_ascii=False)}\n</tool_response><|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n"
                    )
                    tool_ids = tokenizer.encode(tool_resp_txt, add_special_tokens=False)
                    s["full_ids"].extend(tool_ids)
                    s["active_mask"].extend([False] * len(tool_ids))
                    if len(s["full_ids"]) >= max_total_seq_len - 1024:
                        s["active"] = False

            proved_so_far = sum(1 for x in sw_slots if x["proved"])
            q_so_far = sum(x["used_lean_query"] for x in sw_slots)
            print(
                f"[{worker_tag}] subwave {sw_idx}/{n_subwaves} turn={turn}/{max_turns} "
                f"batch={len(live)}/{safe_batch} repl={len(repl_jobs)} queries={q_so_far} "
                f"proved={proved_so_far}/{len(sw_slots)} ({time.time()-t_turn:.1f}s)",
                flush=True,
            )
        torch.cuda.empty_cache()

    by_p: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(problems))}
    for s in slots:
        by_p[s["p_idx"]].append(s)

    final_outputs = []
    for p_idx, prob in enumerate(problems):
        p_slots = by_p[p_idx]
        golden_records = []
        trajs = []
        for s in p_slots:
            # Export golden trajectories ONLY for pure from-scratch (`not s["has_prefix"]`) proved theorems!
            if s["proved"] and s["proved_proof"] and (not s["has_prefix"]):
                sub_id = f"call_submit_g{s['g_idx']}"
                msgs_export = [dict(m) for m in s["oai_msgs"]]
                msgs_export.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "skip_loss": True,
                        "tool_calls": [
                            {
                                "id": sub_id,
                                "type": "function",
                                "function": {"name": "submit", "arguments": json.dumps({"proof": s["proved_proof"]}, ensure_ascii=False)},
                            }
                        ],
                    }
                )
                msgs_export.append({"role": "tool", "tool_call_id": sub_id, "name": "submit", "content": json.dumps({"status": "submitted"}, ensure_ascii=False)})
                golden_records.append(
                    {
                        "id": prob.get("base_id") or prob["id"],
                        "source": f"rl_v7_onpolicy_{prob.get('source', 'train')}_t{s['turns_used']}_q{s['used_lean_query']}",
                        "statement": s["stmt"],
                        "statement_zh": s["stmt_zh"],
                        "num_turns": s["turns_used"],
                        "used_lean_query": s["used_lean_query"],
                        "gen_tokens": len(s["old_logps"]),
                        "messages": msgs_export,
                    }
                )

            f_ids = s["full_ids"]
            a_msk = s["active_mask"]
            o_lps = s["old_logps"]
            if len(f_ids) > max_total_seq_len:
                act_kept = sum(1 for x in a_msk[1:max_total_seq_len] if x)
                f_ids = f_ids[:max_total_seq_len]
                a_msk = a_msk[:max_total_seq_len]
                o_lps = o_lps[:act_kept]

            trajs.append(
                {
                    "full_ids": f_ids,
                    "active_mask": a_msk,
                    "gen_logps": o_lps,
                    "proved": s["proved"],
                    "has_goals": s["has_goals"],
                    "max_verified_haves": s["max_verified_haves"],
                    "lean_check_calls": s["lean_check_calls"],
                    "used_lean_query": s["used_lean_query"],
                    "informative_lean_query": s["informative_lean_query"],
                    "valid_tool_calls": s["valid_tool_calls"],
                    "truncated_turns": s["truncated_turns"],
                    "turns_used": s["turns_used"],
                    "gen_tokens": len(o_lps),
                }
            )

        if mode == "eval":
            solved_flags = [1.0 if t["proved"] else 0.0 for t in trajs]
            final_outputs.append(
                {
                    "id": prob["id"],
                    "eval_split": prob.get("eval_split", "unknown"),
                    "pass_at_1": solved_flags[0] if solved_flags else 0.0,
                    "mean_score": sum(solved_flags) / max(1, len(solved_flags)),
                    "any_solved": 1.0 if any(t["proved"] for t in trajs) else 0.0,
                    "proved_count": int(sum(solved_flags)),
                    "attempts": len(trajs),
                    "truncated_attempts": sum(1 for t in trajs if t["truncated_turns"] > 0),
                    "query_calls": sum(t["used_lean_query"] for t in trajs),
                    "avg_turns": round(sum(t["turns_used"] for t in trajs) / max(1, len(trajs)), 2),
                    "avg_gen_tokens": round(sum(t["gen_tokens"] for t in trajs) / max(1, len(trajs)), 1),
                    "golden_records": golden_records,
                }
            )
            continue

        # V8 Clean Verifier Reward (STRICTLY 0.0 reward for lean_query -> eliminates V7 query-spam reward hacking!)
        any_proved = any(t["proved"] for t in trajs)
        rewards: list[float] = []
        for t in trajs:
            if t["proved"]:
                # Pure binary proof reward (+1.0) — zero compression bias, zero query hacking!
                rewards.append(1.0)
            elif t["truncated_turns"] > 0 and t["valid_tool_calls"] == 0:
                rewards.append(-0.04)
            elif t["lean_check_calls"] == 0 and t["used_lean_query"] > 0:
                # Discourage wasting an entire trajectory spamming lean_query without attempting lean_check
                rewards.append(-0.03)
            elif not any_proved:
                r_tie = 0.0
                if t["has_goals"]:
                    r_tie += 0.05 + 0.03 * min(3, t["max_verified_haves"])
                elif t["lean_check_calls"] > 0:
                    r_tie += 0.01
                rewards.append(min(0.15, r_tie))
            else:
                rewards.append(0.0)

        mean_r = sum(rewards) / max(1, len(rewards))
        var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))
        std_r = math.sqrt(var_r)

        cispo_samples = []
        if std_r >= 1e-4:
            for t, r in zip(trajs, rewards):
                adv = max(-3.0, min(3.0, (r - mean_r) / (std_r + 1e-5)))
                act_cnt = sum(1 for x in t["active_mask"][1:] if x)
                if abs(adv) < 1e-4 or act_cnt <= 0 or act_cnt != len(t["gen_logps"]):
                    continue
                cispo_samples.append(
                    {
                        "full_ids": t["full_ids"],
                        "active_mask": t["active_mask"],
                        "gen_logps": t["gen_logps"],
                        "adv": float(adv),
                        "reward": float(r),
                        "proved": bool(t["proved"]),
                    }
                )

        final_outputs.append(
            {
                "id": prob["id"],
                "source": prob.get("source", "unknown"),
                "curriculum_tier": int(prob.get("curriculum_tier", 3)),
                "proved_in_group": sum(1 for t in trajs if t["proved"]),
                "group_size": len(trajs),
                "query_calls_in_group": sum(t["used_lean_query"] for t in trajs),
                "mean_reward": round(mean_r, 4),
                "std_reward": round(std_r, 4),
                "truncated_in_group": sum(1 for t in trajs if t["truncated_turns"] > 0),
                "cispo_samples": cispo_samples,
                "golden_records": golden_records,
            }
        )
    return final_outputs
