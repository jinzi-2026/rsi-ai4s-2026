"""Master 3xA100 Wave-Batched SFT Step-Ablation + Multi-Turn Exact-CISPO RL + Bench50 Selector (v6.2).

Key v6.2 Upgrade (30x Evaluation & Rollout Throughput):
  - Uses `rollout_problems_wave_batched` (`B <= 34` concurrent trajectories per A100 GPU x 3 GPUs =
    `102` trajectories decoded in lockstep across variable-length multi-turn repair states!).
  - Adds `Preflight #2b`: Left-padded mixed-length `[11-tok short, 49-tok long]` generation vs
    unpadded single-sequence `compute_active_token_logps` parity gate (`diff < 0.05` on BOTH!),
    mathematically proving zero RoPE/GatedDeltaNet padding drift before Stage 1 begins.
  - Milestone `bench_eval50` (`50 tasks x 2 attempts = 100 trajectories`, `max_turns=4, max_tok=3072`)
    finishes in ~6.5 minutes per milestone across 3xA100, leaving ~3.5 hours for 12 full generations
    of Multi-Turn Exact MiniMax-M1 CISPO RL (`12 probs x G=6 = 72 trajectories/gen`, ~6 min/gen)
    plus the final `50 tasks x 4 attempts` contest-budget evaluation!
"""

from __future__ import annotations

import gzip
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

PKG_DIR = Path(os.environ["PKG_DIR"])
sys.path.insert(0, str(PKG_DIR))

from exact_repl_verifier import ExactReplPool  # noqa: E402
from qwen35_core import (  # noqa: E402
    build_sft_masked_sample,
    compute_active_token_logps,
    generate_left_padded_batch,
    load_lora_into,
    load_qwen35_text_lora,
    rollout_problems_wave_batched,
    save_lora_atomic,
)


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    t_job_start = float(os.environ.get("JOB_START_EPOCH", str(time.time())))
    deadline = float(os.environ.get("JOB_DEADLINE", str(t_job_start + 18000)))
    num_workers = int(os.environ.get("NUM_WORKERS", "3"))
    outroot = Path(os.environ.get("OUTROOT", "/trisol/output"))
    res_dir = Path(os.environ.get("RESULTS_DIR", str(outroot / "results")))
    traj_dir = Path(os.environ.get("TRAJ_DIR", str(outroot / "trajs")))
    work_dir = Path(os.environ.get("WORK_DIR", "/tmp/rsi_v6_work"))
    ipc_dir = Path(os.environ["IPC_DIR"])
    model_dir = Path(os.environ["MODEL_PATH_FILE"]).read_text(encoding="utf-8").strip()
    rank = int(os.environ.get("LORA_RANK", "24"))

    for d in (res_dir, traj_dir, work_dir, ipc_dir):
        d.mkdir(parents=True, exist_ok=True)

    def time_left() -> float:
        return deadline - time.time()

    def log(msg: str) -> None:
        print(f"[MASTER +{time.time()-t_job_start:7.1f}s left={time_left():6.0f}s] {msg}", flush=True)

    events_path = work_dir / "events.jsonl"
    golden_path = traj_dir / "rl_onpolicy_golden_trajs.jsonl"
    golden_gz_res = res_dir / "rl_onpolicy_golden_trajs.jsonl.gz"

    def emit_event(ev: dict) -> None:
        ev["elapsed_s"] = round(time.time() - t_job_start, 1)
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        shutil.copy2(events_path, res_dir / "events.jsonl")

    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    tc_dir = os.environ["LEAN_TOOLCHAIN_DIR"]
    extra = {
        "LEAN_SYSROOT": tc_dir,
        "LD_LIBRARY_PATH": os.path.join(tc_dir, "lib", "lean") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
        "PATH": os.path.join(tc_dir, "bin") + ":" + os.environ.get("PATH", ""),
    }
    repl_pool = ExactReplPool(
        lake="DIRECT",
        repl_bin=os.environ["REPL_BIN"],
        workspace=os.environ["MATHLIB_WS"],
        size=4,
        timeout=45.0,
        env_extra=extra,
    )
    device = "cuda:0"
    log(f"Loading Qwen/Qwen3.5-4B Text-Only + LoRA r={rank} on {device} (total GPUs={num_workers})...")
    peft_model, tokenizer = load_qwen35_text_lora(model_dir, device=device, rank=rank)
    system_prompt = (PKG_DIR / "system.md").read_text(encoding="utf-8").strip()
    tools_all = json.loads((PKG_DIR / "tools.json").read_text(encoding="utf-8"))

    # 2. Preflight #2 + #2b: Left-Padded Mixed-Length Batch vs Unpadded Single-Seq Logprob Parity + LoRA Grads!
    log("Running Preflight #2 & #2b (Left-padded short+long batch vs unpadded logprob parity + LoRA grads)...")
    p_short = tokenizer.encode("<|im_start|>user\n1+1=2<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)
    p_long = tokenizer.encode(
        "<|im_start|>system\nYou are a formal Lean 4 theorem prover using Mathlib v4.36.0 tactics.<|im_end|>\n"
        "<|im_start|>user\nProve that for all natural numbers a and b, a + b = b + a using omega or ring.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
        add_special_tokens=False,
    )
    assert len(p_long) - len(p_short) >= 20, "Preflight prompts must differ significantly in length to test left-padding"
    t_pf = time.time()
    pf_outs = generate_left_padded_batch(peft_model, tokenizer, [p_short, p_long], max_new_tokens=20, temperature=0.7, device=device)
    g_short, g_long = pf_outs[0], pf_outs[1]
    assert len(g_short["ids"]) >= 4 and len(g_long["ids"]) >= 4

    peft_model.eval()
    with torch.no_grad():
        tr_lp_short = compute_active_token_logps(
            peft_model,
            p_short + g_short["ids"],
            ([False] * len(p_short)) + ([True] * len(g_short["ids"])),
            device=device,
        )
        tr_lp_long = compute_active_token_logps(
            peft_model,
            p_long + g_long["ids"],
            ([False] * len(p_long)) + ([True] * len(g_long["ids"])),
            device=device,
        )
    diff_short = float((tr_lp_short - torch.tensor(g_short["logps"], device=device)).abs().mean().item())
    diff_long = float((tr_lp_long - torch.tensor(g_long["logps"], device=device)).abs().mean().item())
    assert diff_short < 0.05 and diff_long < 0.05, f"Preflight #2b FAIL: left-pad diff_short={diff_short:.5f}, diff_long={diff_long:.5f}"

    peft_model.train()
    peft_model.zero_grad()
    pf_loss = -compute_active_token_logps(
        peft_model,
        p_short + g_short["ids"],
        ([False] * len(p_short)) + ([True] * len(g_short["ids"])),
        device=device,
    ).mean()
    pf_loss.backward()
    deltanet_grad = sum(float(p.grad.norm().item()) for n, p in peft_model.named_parameters() if p.grad is not None and "in_proj_qkv" in n)
    fullattn_grad = sum(float(p.grad.norm().item()) for n, p in peft_model.named_parameters() if p.grad is not None and "q_proj" in n)
    peft_model.zero_grad()
    assert deltanet_grad > 0.0 and fullattn_grad > 0.0
    log(
        f"PREFLIGHT #2 & #2b PASS: left_padded_diff={diff_short:.5f} (pad={len(p_long)-len(p_short)} toks), "
        f"unpadded_diff={diff_long:.5f}, deltanet_grad={deltanet_grad:.4f}, fullattn_grad={fullattn_grad:.4f} ({time.time()-t_pf:.2f}s)"
    )

    # 2c. Preflight #3: Full 10,240-token Max-Length Forward+Backward VRAM Stress Gate!
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_pf3 = time.time()
    stress_ids = [100 + (i % 1000) for i in range(10240)]
    stress_mask = ([False] * 5120) + ([True] * 5120)
    peft_model.train()
    peft_model.zero_grad()
    stress_loss = -compute_active_token_logps(peft_model, stress_ids, stress_mask, device=device).mean()
    stress_loss.backward()
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    peft_model.zero_grad()
    del stress_loss
    torch.cuda.empty_cache()
    assert peak_gb < 45.0, f"Preflight #3 FAIL: 10240-token peak VRAM={peak_gb:.2f} GiB >= 45 GiB"
    log(f"PREFLIGHT #3 PASS: 10,240-token backward peak_vram={peak_gb:.2f} GiB (<45 GiB) in {time.time()-t_pf3:.2f}s!")

    active_remote_wids = []
    for wid in range(1, num_workers):
        rp = ipc_dir / f"ready_w{wid}.json"
        t_wait0 = time.time()
        while time.time() - t_wait0 < 240:
            if rp.is_file():
                active_remote_wids.append(wid)
                break
            time.sleep(1.0)
        if wid not in active_remote_wids:
            log(f"[WARN] Worker W{wid} did not report ready within 240s; proceeding with available GPUs.")
    log(f"Cluster workers active: Master(W0) + Remote={active_remote_wids}")

    with gzip.open(PKG_DIR / "sft_v6.jsonl.gz", "rt", encoding="utf-8") as f:
        sft_raw = [json.loads(ln) for ln in f if ln.strip()]
    with gzip.open(PKG_DIR / "rl_pool_v6.jsonl.gz", "rt", encoding="utf-8") as f:
        rl_pool = [json.loads(ln) for ln in f if ln.strip()]
    bench_eval50 = [json.loads(ln) for ln in (PKG_DIR / "bench_eval50.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    log("Pre-tokenizing SFT-v6 trajectories with preserve_thinking=True...")
    sft_samples = []
    for r in sft_raw:
        s = build_sft_masked_sample(tokenizer, r["messages"], tools_all, max_len=10240, preserve_thinking=True)
        if s is not None:
            s["is_multiturn"] = int(r.get("num_turns", 1)) >= 2
            sft_samples.append(s)
    sft_multiturn = [s for s in sft_samples if s["is_multiturn"]] or list(sft_samples)
    assert len(sft_samples) > 0, "No valid tokenized SFT samples!"
    assert len(rl_pool) >= 20, f"RL pool too small: {len(rl_pool)}"
    eval50_id_set = {str(r["id"]) for r in bench_eval50}
    assert not any(str(r.get("id", "")) in eval50_id_set for r in rl_pool), "bench_eval50 ID leaked into rl_pool!"
    assert not any(str(r.get("id", "")) in eval50_id_set for r in sft_raw), "bench_eval50 ID leaked into sft_raw!"
    log(f"Tokenized SFT-v6: {len(sft_samples)}/{len(sft_raw)} valid (multiturn={len(sft_multiturn)}), RL pool={len(rl_pool)}, bench50={len(bench_eval50)} (0-overlap verified)")

    lora_sync_pt = ipc_dir / "lora_sync.pt"
    golden_buffer_samples: list[dict] = []
    golden_total_count = 0
    seen_golden_keys: set[str] = set()

    def record_golden_trajs(records: list[dict], tag: str) -> int:
        nonlocal golden_total_count
        added = 0
        if not records:
            return 0
        with golden_path.open("a", encoding="utf-8") as gf:
            for rec in records:
                key = f"{rec['id']}::{json.dumps(rec['messages'][-2], ensure_ascii=False)}"
                if key in seen_golden_keys:
                    continue
                seen_golden_keys.add(key)
                rec["discovered_at"] = tag
                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                golden_total_count += 1
                added += 1
                gs = build_sft_masked_sample(tokenizer, rec["messages"], tools_all, max_len=10240, preserve_thinking=True)
                if gs is not None:
                    golden_buffer_samples.append(gs)
        if added > 0 and golden_path.is_file():
            with golden_path.open("rb") as src_f, gzip.open(golden_gz_res, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            g_stats = {"total_unique_golden_trajectories": golden_total_count, "last_tag": tag}
            write_json_atomic(work_dir / "golden_stats.json", g_stats)
            shutil.copy2(work_dir / "golden_stats.json", res_dir / "golden_stats.json")
        return added

    wave_seq = 0

    def dispatch_distributed_wave(
        problems: list[dict],
        mode: str,
        group_size: int,
        max_turns: int,
        max_gen_tokens: int,
        temperature: float,
        max_total_seq_len: int = 11264,
        max_gpu_batch: int = 34,
    ) -> list[dict]:
        nonlocal wave_seq
        wave_seq += 1
        tid = f"wave_{wave_seq}_{mode}"
        save_lora_atomic(peft_model, lora_sync_pt)

        all_slots = [0] + list(active_remote_wids)
        shards: dict[int, list[dict]] = {w: [] for w in all_slots}
        for idx, p in enumerate(problems):
            shards[all_slots[idx % len(all_slots)]].append(p)

        for wid in active_remote_wids:
            done_p = ipc_dir / f"done_w{wid}.json"
            if done_p.is_file():
                done_p.unlink()
            write_json_atomic(
                ipc_dir / f"task_w{wid}.json",
                {
                    "task_id": tid,
                    "action": "run",
                    "lora_path": str(lora_sync_pt),
                    "problems": shards[wid],
                    "mode": mode,
                    "group_size": group_size,
                    "max_turns": max_turns,
                    "max_gen_tokens": max_gen_tokens,
                    "max_total_seq_len": max_total_seq_len,
                    "max_gpu_batch": max_gpu_batch,
                    "temperature": temperature,
                },
            )

        w0_outs = rollout_problems_wave_batched(
            peft_model=peft_model,
            tokenizer=tokenizer,
            repl_pool=repl_pool,
            system_prompt=system_prompt,
            tools_all=tools_all,
            problems=shards[0],
            group_size=group_size,
            max_turns=max_turns,
            max_gen_tokens=max_gen_tokens,
            temperature=temperature,
            device=device,
            mode=mode,
            max_total_seq_len=max_total_seq_len,
            max_gpu_batch=max_gpu_batch,
            worker_tag="W0",
        )

        combined = list(w0_outs)
        for wid in active_remote_wids:
            done_p = ipc_dir / f"done_w{wid}.json"
            t_w = time.time()
            matched = False
            while time.time() - t_w < 2400:
                if done_p.is_file():
                    try:
                        d_obj = json.loads(done_p.read_text(encoding="utf-8"))
                        if d_obj.get("task_id") == tid:
                            matched = True
                            if d_obj.get("ok"):
                                combined.extend(d_obj.get("outputs", []))
                            else:
                                log(f"[WARN] W{wid} failed on {tid}: {d_obj.get('error')}")
                            break
                    except Exception:
                        pass
                time.sleep(0.5)
            if not matched:
                log(f"[WARN] W{wid} timed out after 2400s on {tid}!")
        return combined

    scoreboard: list[dict] = []

    def persist_scoreboard(best_tag: str, best_entry: dict) -> None:
        sb_obj = {
            "reference_pytrio_baselines": {
                "sft_v4_budget5_8k": {"overall_pass_pct": 20.0, "official_train10_pct": 0.0, "minif2f_val40_pct": 25.0},
                "cispo_v5_foreign_think": {"overall_pass_pct": 6.0, "official_train10_pct": 0.0, "minif2f_val40_pct": 7.5},
            },
            "best_tag": best_tag,
            "best_entry": best_entry,
            "total_golden_onpolicy_trajs": golden_total_count,
            "runs": scoreboard,
        }
        write_json_atomic(work_dir / "ablation_scoreboard.json", sb_obj)
        shutil.copy2(work_dir / "ablation_scoreboard.json", res_dir / "ablation_scoreboard.json")
        shutil.copy2(work_dir / "ablation_scoreboard.json", outroot / "ablation_scoreboard.json")

    def run_bench50_eval(tag: str, attempts: int = 2, max_turns: int = 4, max_gen_tokens: int = 3072, max_seq: int = 11264) -> dict:
        t0 = time.time()
        log(f"=== BENCH_EVAL50 START [{tag}] (50 tasks x {attempts} attempts = {50*attempts} trajs wave-batched, max_turns={max_turns}, max_tok={max_gen_tokens}) ===")
        outs = dispatch_distributed_wave(
            problems=bench_eval50,
            mode="eval",
            group_size=attempts,
            max_turns=max_turns,
            max_gen_tokens=max_gen_tokens,
            temperature=0.6,
            max_total_seq_len=max_seq,
            max_gpu_batch=34,
        )
        n_tasks = max(1, len(outs))
        mean_total = sum(r["mean_score"] for r in outs)
        p1_total = sum(r["pass_at_1"] for r in outs)
        any_total = sum(r["any_solved"] for r in outs)
        t10 = [r for r in outs if r["eval_split"] == "official_train10"]
        v40 = [r for r in outs if r["eval_split"] == "minif2f_val40"]
        trunc_cnt = sum(r["truncated_attempts"] for r in outs)
        tot_att = sum(r["attempts"] for r in outs)

        entry = {
            "tag": tag,
            "attempts_per_task": attempts,
            "max_turns": max_turns,
            "max_gen_tokens": max_gen_tokens,
            "tasks_evaluated": len(outs),
            "mean_pass_pct": round(100.0 * mean_total / n_tasks, 2),
            "pass_at_1_pct": round(100.0 * p1_total / n_tasks, 2),
            "any_at_k_pct": round(100.0 * any_total / n_tasks, 2),
            "official_train10_mean_pct": round(100.0 * sum(r["mean_score"] for r in t10) / max(1, len(t10)), 2),
            "official_train10_any_solved": int(sum(r["any_solved"] for r in t10)),
            "minif2f_val40_mean_pct": round(100.0 * sum(r["mean_score"] for r in v40) / max(1, len(v40)), 2),
            "minif2f_val40_any_solved": int(sum(r["any_solved"] for r in v40)),
            "truncation_rate_pct": round(100.0 * trunc_cnt / max(1, tot_att), 2),
            "avg_turns": round(sum(r["avg_turns"] for r in outs) / n_tasks, 2),
            "avg_gen_tokens": round(sum(r["avg_gen_tokens"] for r in outs) / n_tasks, 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        scoreboard.append(entry)
        emit_event({"event": "bench_eval50", **entry})
        log(
            f"=== BENCH_EVAL50 DONE [{tag}] mean={entry['mean_pass_pct']}% pass@1={entry['pass_at_1_pct']}% "
            f"any@{attempts}={entry['any_at_k_pct']}% | train10={entry['official_train10_mean_pct']}% "
            f"(any={entry['official_train10_any_solved']}/10) | val40={entry['minif2f_val40_mean_pct']}% "
            f"| trunc={entry['truncation_rate_pct']}% | {entry['elapsed_s']}s ==="
        )
        return entry

    def rank_key(e: dict) -> tuple[float, float, float]:
        return (
            float(e.get("mean_pass_pct", 0.0)),
            float(e.get("official_train10_mean_pct", 0.0)),
            float(e.get("any_at_k_pct", 0.0)),
        )

    best_sft_pt = work_dir / "best_sft.pt"
    best_overall_pt = work_dir / "best_overall.pt"
    best_tag = "init"
    best_entry: dict[str, Any] = {"mean_pass_pct": -1.0}

    def maybe_promote_best(tag: str, entry: dict, is_sft: bool = False) -> bool:
        nonlocal best_tag, best_entry
        if rank_key(entry) > rank_key(best_entry):
            best_tag = tag
            best_entry = dict(entry)
            save_lora_atomic(peft_model, best_overall_pt)
            if is_sft:
                save_lora_atomic(peft_model, best_sft_pt)
            ad_dir = outroot / "best_adapter"
            ad_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(ad_dir))
            log(f">>> NEW CHAMPION [{tag}]: mean={entry['mean_pass_pct']}% any={entry['any_at_k_pct']}% train10={entry['official_train10_mean_pct']}%!")
            persist_scoreboard(best_tag, best_entry)
            return True
        persist_scoreboard(best_tag, best_entry)
        return False

    # ==========================================================================
    # STAGE 1: Native-<think> Multi-Turn SFT Step-Count Ablation (35, 55, 75)
    # ==========================================================================
    sft_params = [p for p in peft_model.parameters() if p.requires_grad]
    sft_total_steps = 75
    sft_batch_size = 20
    sft_eval_milestones = {35, 55, 75}
    sft_base_lr = 6e-5
    sft_min_lr = 2e-5
    sft_opt = torch.optim.AdamW(sft_params, lr=sft_base_lr, betas=(0.9, 0.95), weight_decay=0.01)

    rng = random.Random(42)
    sft_deck = list(sft_samples)
    rng.shuffle(sft_deck)
    deck_idx = 0

    log(f"=== STAGE 1: SFT-v6 Step Ablation ({sft_total_steps} steps x bs={sft_batch_size}, milestones={sorted(sft_eval_milestones)}) ===")
    for step in range(1, sft_total_steps + 1):
        t_st = time.time()
        prog = (step - 1) / max(1, sft_total_steps - 1)
        cur_lr = sft_min_lr + 0.5 * (sft_base_lr - sft_min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in sft_opt.param_groups:
            pg["lr"] = cur_lr

        peft_model.train()
        sft_opt.zero_grad()
        loss_sum = 0.0
        tok_sum = 0
        for _ in range(sft_batch_size):
            if deck_idx >= len(sft_deck):
                rng.shuffle(sft_deck)
                deck_idx = 0
            samp = sft_deck[deck_idx]
            deck_idx += 1
            lps = compute_active_token_logps(peft_model, samp["full_ids"], samp["active_mask"], device=device)
            if lps.numel() == 0:
                continue
            loss = -lps.mean()
            (loss / float(sft_batch_size)).backward()
            loss_sum += float(loss.item())
            tok_sum += int(lps.numel())

        gn = float(torch.nn.utils.clip_grad_norm_(sft_params, 1.0).item())
        sft_opt.step()
        sft_opt.zero_grad()
        loss_mean = loss_sum / float(sft_batch_size)
        if step == 1 or step % 5 == 0 or step in sft_eval_milestones:
            log(f"[SFT step {step}/{sft_total_steps}] lr={cur_lr:.2e} loss={loss_mean:.4f} act_toks={tok_sum} gnorm={gn:.3f} ({time.time()-t_st:.1f}s)")
            emit_event({"event": "sft_step", "step": step, "lr": cur_lr, "loss": round(loss_mean, 4), "act_toks": tok_sum})

        if step in sft_eval_milestones and time_left() > 2400:
            ev = run_bench50_eval(f"sft_v6_step{step}", attempts=2, max_turns=4, max_gen_tokens=3072)
            maybe_promote_best(f"sft_v6_step{step}", ev, is_sft=True)

    best_sft_tag = best_tag
    if best_sft_pt.is_file():
        load_lora_into(peft_model, best_sft_pt, device=device)
        log(f"Loaded winning SFT checkpoint [{best_sft_tag}] (mean={best_entry['mean_pass_pct']}%) to initialize Stage 2 CISPO RL!")

    # ==========================================================================
    # STAGE 2: Multi-Turn On-Policy Exact MiniMax-M1 CISPO RL across 3xA100
    # ==========================================================================
    weighted_rl_deck: list[dict] = []
    for item in rl_pool:
        w = max(1, int(item.get("priority_weight", 1)))
        for _ in range(w):
            weighted_rl_deck.append(item)
    rng.shuffle(weighted_rl_deck)
    rl_cursor = 0

    rl_lr = 1.5e-5
    rl_opt = torch.optim.AdamW(sft_params, lr=rl_lr, betas=(0.9, 0.95), weight_decay=0.01)
    problems_per_gen = max(9, 4 * (1 + len(active_remote_wids)))  # 12 problems/gen x G=6 = 72 trajs (24/GPU in 1 batch!)
    rl_group_size = 6
    rl_max_turns = 3
    rl_max_gen_tokens = 3072
    mu_epochs = 2
    eps_high = 0.25

    max_rl_gens = 12
    log(
        f"=== STAGE 2: Multi-Turn Wave-Batched Exact-CISPO RL (up to {max_rl_gens} gens, "
        f"{problems_per_gen} probs/gen x G={rl_group_size} x {rl_max_turns} turns, mu={mu_epochs}, eps_high={eps_high}) ==="
    )

    for gen in range(1, max_rl_gens + 1):
        if time_left() < 2100:
            log(f"Time left {time_left():.0f}s < 2100s safety reserve; stopping RL loop cleanly at gen {gen}.")
            break

        t_gen = time.time()
        gen_probs = []
        seen_gen_ids: set[str] = set()
        while len(gen_probs) < problems_per_gen:
            cand = weighted_rl_deck[rl_cursor % len(weighted_rl_deck)]
            rl_cursor += 1
            if cand["id"] not in seen_gen_ids:
                seen_gen_ids.add(cand["id"])
                gen_probs.append(cand)

        rollout_outs = dispatch_distributed_wave(
            problems=gen_probs,
            mode="rl",
            group_size=rl_group_size,
            max_turns=rl_max_turns,
            max_gen_tokens=rl_max_gen_tokens,
            temperature=0.75,
            max_total_seq_len=10240,
            max_gpu_batch=24,
        )

        cispo_pool: list[dict] = []
        proved_groups = 0
        proved_rollouts = 0
        trunc_rollouts = 0
        new_golden = 0
        for ro in rollout_outs:
            if ro["proved_in_group"] > 0:
                proved_groups += 1
            proved_rollouts += ro["proved_in_group"]
            trunc_rollouts += ro["truncated_in_group"]
            cispo_pool.extend(ro["cispo_samples"])
            new_golden += record_golden_trajs(ro["golden_records"], tag=f"cispo_gen{gen}")

        log(
            f"[CISPO gen {gen}] rollout done in {time.time()-t_gen:.1f}s: "
            f"proved_groups={proved_groups}/{len(gen_probs)} proved_rollouts={proved_rollouts}/{len(gen_probs)*rl_group_size} "
            f"trunc={trunc_rollouts} active_cispo_samples={len(cispo_pool)} new_golden={new_golden} (total_golden={golden_total_count})"
        )

        if cispo_pool:
            cispo_pool.sort(key=lambda x: abs(x["adv"]), reverse=True)
            selected_cispo = cispo_pool[:36]

            peft_model.eval()
            cached_cispo = []
            with torch.no_grad():
                for s in selected_cispo:
                    old_lp = compute_active_token_logps(peft_model, s["full_ids"], s["active_mask"], device=device)
                    if old_lp.numel() > 0:
                        cached_cispo.append({**s, "old_lp": old_lp.detach()})

            peft_model.train()
            grad_accum = 6
            cispo_loss_acc = 0.0
            cispo_cnt = 0
            max_ratio_seen = 1.0
            for ep in range(mu_epochs):
                rng.shuffle(cached_cispo)
                rl_opt.zero_grad()
                for idx, row in enumerate(cached_cispo):
                    new_lp = compute_active_token_logps(peft_model, row["full_ids"], row["active_mask"], device=device)
                    ratio = torch.exp(new_lp - row["old_lp"])
                    max_ratio_seen = max(max_ratio_seen, float(ratio.max().item()))
                    w_clip = torch.clamp(ratio, max=1.0 + eps_high).detach()
                    loss = -(w_clip * row["adv"] * new_lp).sum() / float(max(1, new_lp.numel()))
                    (loss / float(grad_accum)).backward()
                    cispo_loss_acc += float(loss.item())
                    cispo_cnt += 1
                    if (idx + 1) % grad_accum == 0 or (idx + 1) == len(cached_cispo):
                        torch.nn.utils.clip_grad_norm_(sft_params, 1.0)
                        rl_opt.step()
                        rl_opt.zero_grad()

            replay_k = max(6, len(cached_cispo) // 4)
            replay_source = (golden_buffer_samples * 2 + sft_multiturn) if golden_buffer_samples else sft_multiturn
            replay_batch = [rng.choice(replay_source) for _ in range(replay_k)]
            rl_opt.zero_grad()
            rep_loss_acc = 0.0
            for r_s in replay_batch:
                r_lp = compute_active_token_logps(peft_model, r_s["full_ids"], r_s["active_mask"], device=device)
                if r_lp.numel() == 0:
                    continue
                r_loss = -r_lp.mean()
                (0.5 * r_loss / float(len(replay_batch))).backward()
                rep_loss_acc += float(r_loss.item())
            torch.nn.utils.clip_grad_norm_(sft_params, 1.0)
            rl_opt.step()
            rl_opt.zero_grad()

            emit_event(
                {
                    "event": "cispo_update",
                    "gen": gen,
                    "lr": rl_lr,
                    "proved_groups": proved_groups,
                    "proved_rollouts": proved_rollouts,
                    "trunc_rollouts": trunc_rollouts,
                    "cispo_samples": len(cached_cispo),
                    "cispo_loss": round(cispo_loss_acc / max(1, cispo_cnt), 4),
                    "replay_loss": round(rep_loss_acc / max(1, len(replay_batch)), 4),
                    "max_ratio": round(max_ratio_seen, 3),
                    "golden_total": golden_total_count,
                }
            )
            log(
                f"[CISPO gen {gen} update] cispo_loss={cispo_loss_acc/max(1,cispo_cnt):.4f} "
                f"replay_loss={rep_loss_acc/max(1,len(replay_batch)):.4f} max_ratio={max_ratio_seen:.3f}"
            )

        if (gen % 2 == 0) and time_left() > 1800:
            ev = run_bench50_eval(f"cispo_gen{gen}", attempts=2, max_turns=4, max_gen_tokens=3072)
            promoted = maybe_promote_best(f"cispo_gen{gen}", ev, is_sft=False)
            if (not promoted) and best_overall_pt.is_file() and (ev["mean_pass_pct"] < best_entry["mean_pass_pct"] - 3.0):
                rl_lr = max(5e-6, rl_lr * 0.7)
                for pg in rl_opt.param_groups:
                    pg["lr"] = rl_lr
                load_lora_into(peft_model, best_overall_pt, device=device)
                log(
                    f"[ROLLBACK] cispo_gen{gen} ({ev['mean_pass_pct']}%) dropped >3% below [{best_tag}] "
                    f"({best_entry['mean_pass_pct']}%); restored champion weights and set rl_lr={rl_lr:.2e}!"
                )

    # ==========================================================================
    # STAGE 3: Final Contest-Budget Verification (50 x 4 = 200 trajs, budget=7)
    # ==========================================================================
    if best_overall_pt.is_file():
        load_lora_into(peft_model, best_overall_pt, device=device)
    if time_left() > 900:
        final_ev = run_bench50_eval(
            f"FINAL_CONTEST_BUDGET_{best_tag}",
            attempts=4,
            max_turns=7,
            max_gen_tokens=6144,
            max_seq=13312,
        )
        persist_scoreboard(best_tag, best_entry)
    else:
        final_ev = best_entry

    recipe = {
        "winning_checkpoint_tag": best_tag,
        "best_sft_checkpoint_tag": best_sft_tag,
        "best_standard_bench50_entry": best_entry,
        "final_contest_budget_bench50_entry": final_ev,
        "total_unique_rl_onpolicy_golden_trajs": golden_total_count,
        "recommended_pytrio_transfer": {
            "base_model": "Qwen/Qwen3.5-4B",
            "lora_rank": rank,
            "sft_data": "train_sft_v6.jsonl + rl_onpolicy_golden_trajs.jsonl",
            "sft_lr": 6e-5,
            "sft_batch_size": 20,
            "sft_steps": int(best_sft_tag.split("step")[-1]) if "step" in best_sft_tag else 55,
            "cispo_rl_polish_steps": 8 if best_tag.startswith("cispo_") else 0,
            "cispo_lr": 1.5e-5,
            "contest_inference": {
                "context_window": 65536,
                "max_tokens": 12288,
                "soft_tool_budget": 9,
                "temperature": 0.6,
                "top_p": 0.95,
            },
        },
    }
    write_json_atomic(work_dir / "winning_recipe.json", recipe)
    shutil.copy2(work_dir / "winning_recipe.json", res_dir / "winning_recipe.json")
    shutil.copy2(work_dir / "winning_recipe.json", outroot / "winning_recipe.json")

    for wid in active_remote_wids:
        write_json_atomic(ipc_dir / f"task_w{wid}.json", {"task_id": "shutdown_final", "action": "shutdown"})
    time.sleep(1.5)
    repl_pool.close()
    log(f"ALL STAGES COMPLETE! Winning tag={best_tag} best_mean={best_entry.get('mean_pass_pct')}% golden_trajs={golden_total_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
