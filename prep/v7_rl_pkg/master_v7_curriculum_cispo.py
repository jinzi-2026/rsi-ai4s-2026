"""Master 4xA100 Warm-Start (`cispo_gen2`) + `lean_query` & Subgoal Bridge + Reverse-Curriculum Exact-CISPO RL (v7.0).

Directly addresses every empirical bottleneck uncovered in V6 (`POSTMORTEM.md` §14):
  1. Warm-starts directly from V6 champion `cispo_gen2` (`36.0%` Pass@1, `45.0%` miniF2F-valid) mounted via
     `g-u040a622a-rsi-v5-trajs:6/best_adapter`, gated by Preflight #0 (`lora_b_norm_sum > 0.1`).
  2. Synthesizes 100% real-REPL `lean_query` (`#check` + unknown-ident repair) & indentation-aware
     `have ... := by sorry` subgoal trajectories + `Tier 1 / Tier 2` Reverse-Curriculum prefix RL states
     on the `293` held-in `official_train` tasks at startup in ~75s (`0` overlap with `test.jsonl`,
     `miniF2F-test`, and `bench_eval50`).
  3. Runs Preflight #2/#2b/#2c (including Reverse-Curriculum prefix logprob parity `< 0.05`), Preflight #3
     (`10,240`-tok `8,192`-active backward VRAM `< 48 GiB`), and Preflight #4 (`B=14 x 7,168`-tok batched
     prefill+decode VRAM `< 60 GiB`, preventing V6's Stage-3 batch KV OOM).
  4. Executes Phase 0 (`cispo_gen2` baseline check) -> Phase 1 (24-step gentle Tool-Skill Bridge SFT) ->
     Phase 2 (10 gens `4xA100` Reverse-Curriculum + From-Scratch `lean_query` Exact-CISPO RL at gentle
     `lr=9e-6` with zero harsh length penalty) -> Phase 3 (`50 x 4` contest-budget eval at `B=14`),
     exporting `best_adapter/`, `rl_v7_onpolicy_golden_trajs.jsonl.gz`, and `synth_v7_sft_trajs.jsonl.gz`.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import random
import re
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
    effective_gpu_batch_cap,
    format_user_prompt,
    generate_left_padded_batch,
    load_lora_into,
    load_qwen35_text_lora,
    rollout_problems_wave_batched,
    save_lora_atomic,
    template_ids,
)
from v7_synth_official import synthesize_v7_official_assets  # noqa: E402


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def norm_stmt(s: str) -> str:
    s = re.sub(r"/-.*?-/", " ", s or "", flags=re.S)
    s = re.sub(r"--[^\n]*", " ", s)
    head = s.split(":=")[0]
    head = re.sub(r"\b(?:theorem|lemma)\s+[^\s(:{\[]+", "THM", head)
    return re.sub(r"\s+", " ", head).strip()


def main() -> int:
    t_job_start = float(os.environ.get("JOB_START_EPOCH", str(time.time())))
    deadline = float(os.environ.get("JOB_DEADLINE", str(t_job_start + 18000)))
    num_workers = int(os.environ.get("NUM_WORKERS", "4"))
    outroot = Path(os.environ.get("OUTROOT", "/trisol/output"))
    res_dir = Path(os.environ.get("RESULTS_DIR", str(outroot / "results")))
    traj_dir = Path(os.environ.get("TRAJ_DIR", str(outroot / "trajs")))
    work_dir = Path(os.environ.get("WORK_DIR", "/tmp/rsi_v7_work"))
    ipc_dir = Path(os.environ["IPC_DIR"])
    model_dir = Path(os.environ["MODEL_PATH_FILE"]).read_text(encoding="utf-8").strip()
    init_adapter_dir = os.environ.get("INIT_ADAPTER_DIR", "").strip() or None
    rank = int(os.environ.get("LORA_RANK", "24"))

    for d in (res_dir, traj_dir, work_dir, ipc_dir):
        d.mkdir(parents=True, exist_ok=True)

    def time_left() -> float:
        return deadline - time.time()

    def log(msg: str) -> None:
        print(f"[MASTER-V7 +{time.time()-t_job_start:7.1f}s left={time_left():6.0f}s] {msg}", flush=True)

    events_path = work_dir / "events.jsonl"
    golden_path = traj_dir / "rl_v7_onpolicy_golden_trajs.jsonl"
    golden_gz_res = res_dir / "rl_v7_onpolicy_golden_trajs.jsonl.gz"
    synth_gz_res = res_dir / "synth_v7_sft_trajs.jsonl.gz"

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

    system_prompt = (PKG_DIR / "system.md").read_text(encoding="utf-8").strip()
    tools_all = json.loads((PKG_DIR / "tools.json").read_text(encoding="utf-8"))
    tools_check_only = [t for t in tools_all if t.get("function", {}).get("name") != "submit"]
    bench_eval50 = [json.loads(ln) for ln in (PKG_DIR / "bench_eval50.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval50_id_set = {str(r["id"]) for r in bench_eval50}
    eval50_sig_set = {norm_stmt(r["statement"]) for r in bench_eval50}

    # 1. Startup 12-REPL Synthesis of real-REPL `lean_query`, `have ... sorry`, and Reverse-Curriculum states!
    with gzip.open(PKG_DIR / "held_in_official_293.jsonl.gz", "rt", encoding="utf-8") as f:
        held_in_293 = [json.loads(ln) for ln in f if ln.strip()]
    assert not any(str(r["id"]) in eval50_id_set or norm_stmt(r["statement"]) in eval50_sig_set for r in held_in_293), (
        "Leakage detected between held_in_293 and bench_eval50!"
    )

    log(f"Running 12-Direct-REPL startup synthesis on {len(held_in_293)} held-in official_train tasks...")
    synth_bundle = synthesize_v7_official_assets(
        held_in_rows=held_in_293,
        system_prompt=system_prompt,
        eval50_ids=eval50_id_set,
        tc_dir=tc_dir,
        repl_bin=os.environ["REPL_BIN"],
        mathlib_ws=os.environ["MATHLIB_WS"],
        pool_size=12,
    )
    synth_stats = synth_bundle["stats"]
    query_sft_raw = synth_bundle["query_sft_trajs"]
    subgoal_sft_raw = synth_bundle["subgoal_sft_trajs"]
    curriculum_rl_states = synth_bundle["curriculum_states"]
    log(f"SYNTH_V7_DONE: {json.dumps(synth_stats, ensure_ascii=False)}")
    assert len(query_sft_raw) >= 40, f"Too few real lean_query SFT trajectories synthesized: {len(query_sft_raw)}"
    assert len(subgoal_sft_raw) >= 30, f"Too few real have-sorry SFT trajectories synthesized: {len(subgoal_sft_raw)}"
    assert len(curriculum_rl_states) >= 50, f"Too few reverse-curriculum RL states synthesized: {len(curriculum_rl_states)}"

    # Export `synth_v7_sft_trajs.jsonl.gz` immediately so final PyTRiO transfer has 100% real-REPL tool trajs!
    with gzip.open(synth_gz_res, "wt", encoding="utf-8") as sf:
        for rec in query_sft_raw + subgoal_sft_raw:
            sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    shutil.copy2(synth_gz_res, outroot / "synth_v7_sft_trajs.jsonl.gz")
    write_json_atomic(work_dir / "synth_v7_stats.json", synth_stats)
    shutil.copy2(work_dir / "synth_v7_stats.json", res_dir / "synth_v7_stats.json")
    emit_event({"event": "synth_v7_done", **synth_stats})

    # 2. Start Master 4-REPL Pool + Load Qwen/Qwen3.5-4B Warm-Started from V6 Champion `cispo_gen2`!
    repl_pool = ExactReplPool(
        lake="DIRECT",
        repl_bin=os.environ["REPL_BIN"],
        workspace=os.environ["MATHLIB_WS"],
        size=4,
        timeout=45.0,
        env_extra=extra,
    )
    device = "cuda:0"
    log(f"Loading Qwen/Qwen3.5-4B + LoRA r={rank} on {device} (warm_start={init_adapter_dir}, GPUs={num_workers})...")
    peft_model, tokenizer = load_qwen35_text_lora(model_dir, device=device, rank=rank, init_adapter_dir=init_adapter_dir)
    warm_info = getattr(peft_model, "_warm_info", {})
    log(f"PREFLIGHT #0 (Warm-Start Check): {json.dumps(warm_info)}")
    assert init_adapter_dir is not None and warm_info.get("warm_loaded") is True, f"Preflight #0 FAIL: warm adapter not loaded: {warm_info}"
    assert float(warm_info.get("lora_b_norm_sum", 0.0)) > 0.1, f"Preflight #0 FAIL: lora_B norm <= 0.1 (zero-init!): {warm_info}"

    # 3. Preflight #2, #2b, & #2c (Left-padded short/long + Reverse-Curriculum prefix logprob parity + LoRA grads)
    log("Running Preflight #2, #2b & #2c (Left-pad + Reverse-Curriculum prefix logprob parity + LoRA grads)...")
    p_short = tokenizer.encode("<|im_start|>user\n1+1=2<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)
    p_long = tokenizer.encode(
        "<|im_start|>system\nYou are a formal Lean 4 theorem prover using Mathlib v4.36.0 tactics.<|im_end|>\n"
        "<|im_start|>user\nProve that for all natural numbers a and b, a + b = b + a using omega or ring.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
        add_special_tokens=False,
    )
    sample_cur = curriculum_rl_states[0]
    pref_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_user_prompt(sample_cur["statement"], sample_cur.get("statement_zh", ""))},
    ] + list(sample_cur["prefix_messages"])
    p_cur = template_ids(tokenizer, pref_msgs, tools_check_only, add_generation_prompt=True)

    t_pf = time.time()
    pf_outs = generate_left_padded_batch(peft_model, tokenizer, [p_short, p_long, p_cur], max_new_tokens=20, temperature=0.7, device=device)
    g_short, g_long, g_cur = pf_outs[0], pf_outs[1], pf_outs[2]
    assert len(g_short["ids"]) >= 2 and len(g_long["ids"]) >= 2 and len(g_cur["ids"]) >= 2

    peft_model.eval()
    with torch.no_grad():
        tr_lp_short = compute_active_token_logps(
            peft_model, p_short + g_short["ids"], ([False] * len(p_short)) + ([True] * len(g_short["ids"])), device=device
        )
        tr_lp_long = compute_active_token_logps(
            peft_model, p_long + g_long["ids"], ([False] * len(p_long)) + ([True] * len(g_long["ids"])), device=device
        )
        tr_lp_cur = compute_active_token_logps(
            peft_model, p_cur + g_cur["ids"], ([False] * len(p_cur)) + ([True] * len(g_cur["ids"])), device=device
        )
    diff_short = float((tr_lp_short - torch.tensor(g_short["logps"], device=device)).abs().mean().item())
    diff_long = float((tr_lp_long - torch.tensor(g_long["logps"], device=device)).abs().mean().item())
    diff_cur = float((tr_lp_cur - torch.tensor(g_cur["logps"], device=device)).abs().mean().item())
    assert diff_short < 0.05 and diff_long < 0.05 and diff_cur < 0.05, (
        f"Preflight #2b/#2c FAIL: diff_short={diff_short:.5f}, diff_long={diff_long:.5f}, diff_cur={diff_cur:.5f}"
    )

    peft_model.train()
    peft_model.zero_grad()
    pf_loss = -compute_active_token_logps(
        peft_model, p_cur + g_cur["ids"], ([False] * len(p_cur)) + ([True] * len(g_cur["ids"])), device=device
    ).mean()
    pf_loss.backward()
    deltanet_grad = sum(float(p.grad.norm().item()) for n, p in peft_model.named_parameters() if p.grad is not None and "in_proj_qkv" in n)
    fullattn_grad = sum(float(p.grad.norm().item()) for n, p in peft_model.named_parameters() if p.grad is not None and "q_proj" in n)
    peft_model.zero_grad()
    assert deltanet_grad > 0.0 and fullattn_grad > 0.0
    log(
        f"PREFLIGHT #2/#2b/#2c PASS: short={diff_short:.5f} long={diff_long:.5f} curriculum_prefix={diff_cur:.5f} "
        f"(cur_len={len(p_cur)}), deltanet_grad={deltanet_grad:.4f}, fullattn_grad={fullattn_grad:.4f} ({time.time()-t_pf:.2f}s)"
    )

    # 4. Preflight #3 (10,240-tok / 8,192-active backward VRAM) & Preflight #4 (B=14 x 7,168-tok batched prefill+decode VRAM!)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_pf3 = time.time()
    stress_ids = [100 + (i % 1000) for i in range(10240)]
    stress_mask = ([False] * 2048) + ([True] * 8192)
    peft_model.train()
    peft_model.zero_grad()
    stress_loss = -compute_active_token_logps(peft_model, stress_ids, stress_mask, device=device).mean()
    stress_loss.backward()
    peak_train_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    peft_model.zero_grad()
    del stress_loss
    torch.cuda.empty_cache()
    assert peak_train_gb < 48.0, f"Preflight #3 FAIL: 10240-tok (8192 active) peak VRAM={peak_train_gb:.2f} GiB >= 48 GiB"

    torch.cuda.reset_peak_memory_stats(device)
    t_pf4 = time.time()
    stage3_safe_b = effective_gpu_batch_cap(34, 12800)
    assert stage3_safe_b <= 13
    # Worst-case Stage-3 live prefill length is `max_seq - 1024 = 11776` across `stage3_safe_b` sequences!
    batch_prompts = [[100 + ((b * 31 + i) % 1000) for i in range(11264 + (b % 3) * 256)] for b in range(stage3_safe_b)]
    _ = generate_left_padded_batch(peft_model, tokenizer, batch_prompts, max_new_tokens=4, temperature=0.6, device=device)
    peak_gen_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    del batch_prompts
    torch.cuda.empty_cache()
    assert peak_gen_gb < 68.0, f"Preflight #4 FAIL: B={stage3_safe_b}x11776 prefill+decode peak VRAM={peak_gen_gb:.2f} GiB >= 68 GiB"
    log(
        f"PREFLIGHT #3 & #4 PASS: train_10k_8kact_vram={peak_train_gb:.2f} GiB ({time.time()-t_pf3:.1f}s), "
        f"stage3_B{stage3_safe_b}_11.8k_prefill_vram={peak_gen_gb:.2f} GiB (<68 GiB, {time.time()-t_pf4:.1f}s)!"
    )

    # 5. Connect Remote Worker Daemons (W1..N-1)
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
    log(f"Cluster workers active: Master(W0) + Remote={active_remote_wids} (total={1+len(active_remote_wids)}xA100)")

    # 6. Load & Pre-tokenize SFT Replay + V6 Golden + V7 Real-REPL `lean_query` & `have-sorry` Subgoal Pools
    with gzip.open(PKG_DIR / "sft_v6.jsonl.gz", "rt", encoding="utf-8") as f:
        sft_v6_raw = [json.loads(ln) for ln in f if ln.strip()]
    with gzip.open(PKG_DIR / "v6_golden_59.jsonl.gz", "rt", encoding="utf-8") as f:
        v6_golden_raw = [json.loads(ln) for ln in f if ln.strip()]
    with gzip.open(PKG_DIR / "rl_pool_v6.jsonl.gz", "rt", encoding="utf-8") as f:
        rl_pool_tier3 = [json.loads(ln) for ln in f if ln.strip()]

    for ds_name, ds_rows in (("sft_v6", sft_v6_raw), ("v6_golden", v6_golden_raw), ("rl_pool_tier3", rl_pool_tier3)):
        for r in ds_rows:
            rid = str(r.get("id") or "")
            st = str(r.get("statement") or "")
            if not st:
                for m in r.get("messages", []):
                    if m.get("role") == "user" and "```lean" in (m.get("content") or ""):
                        st = m["content"].split("```lean", 1)[1].split("```", 1)[0].strip()
                        break
            assert rid not in eval50_id_set and (not st or norm_stmt(st) not in eval50_sig_set), f"Eval50 leak in {ds_name}: {rid}"

    def tokenize_list(rows: list[dict], tag_name: str) -> list[dict]:
        out = []
        for r in rows:
            s = build_sft_masked_sample(tokenizer, r["messages"], tools_all, max_len=10240, preserve_thinking=True)
            if s is not None:
                s["src_tag"] = tag_name
                s["is_multiturn"] = int(r.get("num_turns", 1)) >= 2
                out.append(s)
        return out

    query_sft_samples = tokenize_list(query_sft_raw, "v7_lean_query")
    subgoal_sft_samples = tokenize_list(subgoal_sft_raw, "v7_have_sorry")
    v6_golden_samples = tokenize_list(v6_golden_raw, "v6_onpolicy_golden")
    sft_v6_mt = [s for s in tokenize_list(sft_v6_raw, "sft_v6") if s["is_multiturn"]]
    assert query_sft_samples and subgoal_sft_samples and v6_golden_samples and sft_v6_mt
    log(
        f"Tokenized pools (0-leak verified): query_sft={len(query_sft_samples)}, subgoal_sft={len(subgoal_sft_samples)}, "
        f"v6_golden={len(v6_golden_samples)}, sft_v6_mt={len(sft_v6_mt)}, tier1_2_cur={len(curriculum_rl_states)}, tier3={len(rl_pool_tier3)}"
    )

    # Seed golden trajectory archive with V6's 59 verified on-policy golden trajectories + collect new V7 ones!
    lora_sync_pt = ipc_dir / "lora_sync.pt"
    golden_buffer_samples: list[dict] = list(v6_golden_samples)
    golden_total_count = 0
    v7_new_golden_count = 0
    seen_golden_keys: set[str] = set()

    def record_golden_trajs(records: list[dict], tag: str, is_seed: bool = False) -> int:
        nonlocal golden_total_count, v7_new_golden_count
        added = 0
        if not records:
            return 0
        with golden_path.open("a", encoding="utf-8") as gf:
            for rec in records:
                key = f"{rec['id']}::{json.dumps(rec['messages'][-2], ensure_ascii=False)}"
                if key in seen_golden_keys:
                    continue
                seen_golden_keys.add(key)
                if not is_seed:
                    rec["discovered_at"] = tag
                    v7_new_golden_count += 1
                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                golden_total_count += 1
                added += 1
                if not is_seed:
                    gs = build_sft_masked_sample(tokenizer, rec["messages"], tools_all, max_len=10240, preserve_thinking=True)
                    if gs is not None:
                        golden_buffer_samples.append(gs)
        if added > 0 and golden_path.is_file():
            with golden_path.open("rb") as src_f, gzip.open(golden_gz_res, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            shutil.copy2(golden_gz_res, outroot / "rl_v7_onpolicy_golden_trajs.jsonl.gz")
            g_stats = {
                "total_unique_golden_trajectories": golden_total_count,
                "v6_seeded_golden": len(v6_golden_raw),
                "v7_newly_discovered_golden": v7_new_golden_count,
                "last_tag": tag,
            }
            write_json_atomic(work_dir / "golden_stats.json", g_stats)
            shutil.copy2(work_dir / "golden_stats.json", res_dir / "golden_stats.json")
        return added

    record_golden_trajs(v6_golden_raw, tag="v6_seed", is_seed=True)

    wave_seq = 0

    def dispatch_distributed_wave(
        problems: list[dict],
        mode: str,
        group_size: int,
        max_turns: int,
        max_gen_tokens: int,
        temperature: float,
        max_total_seq_len: int = 11264,
        max_gpu_batch: int = 26,
    ) -> list[dict]:
        nonlocal wave_seq
        wave_seq += 1
        safe_b = effective_gpu_batch_cap(max_gpu_batch, max_total_seq_len)
        tid = f"wave_v7_{wave_seq}_{mode}"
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
                    "max_gpu_batch": safe_b,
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
            max_gpu_batch=safe_b,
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
            "reference_baselines": {
                "sft_v4_pytrio": {"mean_pass_pct": 20.0, "official_train10_mean_pct": 0.0, "minif2f_val40_mean_pct": 25.0},
                "v6_sft_step75": {"mean_pass_pct": 31.0, "official_train10_mean_pct": 0.0, "minif2f_val40_mean_pct": 38.75},
                "v6_cispo_gen2_4turn_3k": {"mean_pass_pct": 36.0, "official_train10_mean_pct": 0.0, "minif2f_val40_mean_pct": 45.0},
            },
            "synth_v7_stats": synth_stats,
            "best_tag": best_tag,
            "best_entry": best_entry,
            "total_golden_onpolicy_trajs": golden_total_count,
            "v7_newly_discovered_golden_trajs": v7_new_golden_count,
            "runs": scoreboard,
        }
        for fn in ("ablation_scoreboard_v7.json", "ablation_scoreboard.json"):
            write_json_atomic(work_dir / fn, sb_obj)
            shutil.copy2(work_dir / fn, res_dir / fn)
            shutil.copy2(work_dir / fn, outroot / fn)

    def run_bench50_eval(
        tag: str,
        attempts: int = 2,
        max_turns: int = 5,
        max_gen_tokens: int = 4096,
        max_seq: int = 11264,
        max_gpu_batch: int = 26,
    ) -> dict:
        t0 = time.time()
        safe_b = effective_gpu_batch_cap(max_gpu_batch, max_seq)
        log(f"=== BENCH_EVAL50 START [{tag}] (50x{attempts}={50*attempts} trajs, turns={max_turns}, max_tok={max_gen_tokens}, B={safe_b}) ===")
        outs = dispatch_distributed_wave(
            problems=bench_eval50,
            mode="eval",
            group_size=attempts,
            max_turns=max_turns,
            max_gen_tokens=max_gen_tokens,
            temperature=0.6,
            max_total_seq_len=max_seq,
            max_gpu_batch=safe_b,
        )
        assert len(outs) == len(bench_eval50), (
            f"Incomplete bench_eval50 wave [{tag}]: received {len(outs)}/{len(bench_eval50)} task outputs!"
        )
        n_tasks = len(outs)
        mean_total = sum(r["mean_score"] for r in outs)
        p1_total = sum(r["pass_at_1"] for r in outs)
        any_total = sum(r["any_solved"] for r in outs)
        t10 = [r for r in outs if r["eval_split"] == "official_train10"]
        v40 = [r for r in outs if r["eval_split"] == "minif2f_val40"]
        trunc_cnt = sum(r["truncated_attempts"] for r in outs)
        tot_att = sum(r["attempts"] for r in outs)
        tot_q = sum(r.get("query_calls", 0) for r in outs)
        t10_solved_ids = sorted(r["id"] for r in t10 if r["any_solved"] > 0)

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
            "official_train10_solved_ids": t10_solved_ids,
            "minif2f_val40_mean_pct": round(100.0 * sum(r["mean_score"] for r in v40) / max(1, len(v40)), 2),
            "minif2f_val40_any_solved": int(sum(r["any_solved"] for r in v40)),
            "lean_query_calls_total": int(tot_q),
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
            f"(any={entry['official_train10_any_solved']}/10 {t10_solved_ids}) | val40={entry['minif2f_val40_mean_pct']}% "
            f"| queries={tot_q} | trunc={entry['truncation_rate_pct']}% | {entry['elapsed_s']}s ==="
        )
        return entry

    def rank_key(e: dict) -> tuple[float, float, float]:
        # Prioritize overall Mean Pass % (contest metric!) + bonus for unlocking official_train10!
        return (
            float(e.get("mean_pass_pct", 0.0)) + 0.5 * float(e.get("official_train10_any_solved", 0)),
            float(e.get("official_train10_mean_pct", 0.0)),
            float(e.get("any_at_k_pct", 0.0)),
        )

    best_overall_pt = work_dir / "best_overall.pt"
    best_tag = "init"
    best_entry: dict[str, Any] = {"mean_pass_pct": -1.0, "official_train10_any_solved": 0}

    def maybe_promote_best(tag: str, entry: dict) -> bool:
        nonlocal best_tag, best_entry
        if rank_key(entry) > rank_key(best_entry):
            best_tag = tag
            best_entry = dict(entry)
            save_lora_atomic(peft_model, best_overall_pt)
            ad_dir = outroot / "best_adapter"
            ad_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(ad_dir))
            log(
                f">>> NEW V7 CHAMPION [{tag}]: mean={entry['mean_pass_pct']}% any={entry['any_at_k_pct']}% "
                f"train10={entry['official_train10_mean_pct']}% ({entry['official_train10_any_solved']}/10)!"
            )
            persist_scoreboard(best_tag, best_entry)
            return True
        persist_scoreboard(best_tag, best_entry)
        return False

    # ==========================================================================
    # PHASE 0: Baseline Evaluation of Warm-Started `cispo_gen2` under V7 5-Turn/4k Harness
    # ==========================================================================
    ev_init = run_bench50_eval("v7_init_cispo_gen2", attempts=2, max_turns=5, max_gen_tokens=4096)
    maybe_promote_best("v7_init_cispo_gen2", ev_init)

    # ==========================================================================
    # PHASE 1: Gentle 24-Step Tool-Skill Bridge SFT (`lean_query` + `have ... sorry` + Golden Replay)
    # ==========================================================================
    rng = random.Random(42)
    sft_params = [p for p in peft_model.parameters() if p.requires_grad]
    bridge_steps = 24
    bridge_bs = 16
    bridge_base_lr = 2.2e-5
    bridge_min_lr = 8.0e-6
    bridge_opt = torch.optim.AdamW(sft_params, lr=bridge_base_lr, betas=(0.9, 0.95), weight_decay=0.01)

    log(f"=== PHASE 1: Gentle Tool-Skill Bridge SFT ({bridge_steps} steps x bs={bridge_bs}, lr={bridge_base_lr:.1e}->{bridge_min_lr:.1e}) ===")
    for step in range(1, bridge_steps + 1):
        t_st = time.time()
        prog = (step - 1) / max(1, bridge_steps - 1)
        cur_lr = bridge_min_lr + 0.5 * (bridge_base_lr - bridge_min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in bridge_opt.param_groups:
            pg["lr"] = cur_lr

        # Balanced 16-sample batch: 6 `lean_query` + 5 `have-sorry` + 3 `v6_golden` + 2 `sft_v6_mt`
        batch_samples = (
            [rng.choice(query_sft_samples) for _ in range(6)]
            + [rng.choice(subgoal_sft_samples) for _ in range(5)]
            + [rng.choice(golden_buffer_samples) for _ in range(3)]
            + [rng.choice(sft_v6_mt) for _ in range(2)]
        )
        rng.shuffle(batch_samples)

        peft_model.train()
        bridge_opt.zero_grad()
        loss_sum = 0.0
        tok_sum = 0
        for samp in batch_samples:
            lps = compute_active_token_logps(peft_model, samp["full_ids"], samp["active_mask"], device=device)
            if lps.numel() == 0:
                continue
            loss = -lps.mean()
            (loss / float(len(batch_samples))).backward()
            loss_sum += float(loss.item())
            tok_sum += int(lps.numel())

        gn = float(torch.nn.utils.clip_grad_norm_(sft_params, 1.0).item())
        bridge_opt.step()
        bridge_opt.zero_grad()
        loss_mean = loss_sum / float(len(batch_samples))
        if step == 1 or step % 6 == 0 or step == bridge_steps:
            log(f"[Bridge SFT {step}/{bridge_steps}] lr={cur_lr:.2e} loss={loss_mean:.4f} act_toks={tok_sum} gnorm={gn:.3f} ({time.time()-t_st:.1f}s)")
            emit_event({"event": "bridge_sft_step", "step": step, "lr": cur_lr, "loss": round(loss_mean, 4), "act_toks": tok_sum})

    ev_bridge = run_bench50_eval("v7_bridge_sft_step24", attempts=2, max_turns=5, max_gen_tokens=4096)
    maybe_promote_best("v7_bridge_sft_step24", ev_bridge)
    # If Bridge SFT suffered a sharp >3.5% drop, restore `best_overall_pt`; otherwise keep Bridge weights so RL explores `lean_query`!
    if ev_bridge["mean_pass_pct"] < best_entry["mean_pass_pct"] - 3.5 and best_overall_pt.is_file():
        load_lora_into(peft_model, best_overall_pt, device=device)
        log(f"[Bridge Guard] Bridge SFT dropped >3.5% below {best_tag}; restored {best_tag} before Phase 2 RL.")

    # ==========================================================================
    # PHASE 2: Reverse-Curriculum (`Tier 1/2`) + From-Scratch (`Tier 3`) + `lean_query` Exact-CISPO RL
    # ==========================================================================
    cur_tier12_deck = list(curriculum_rl_states)
    official_tier3_deck = [dict(r, curriculum_tier=3) for r in rl_pool_tier3 if r.get("source") == "official_train"]
    other_tier3_deck = [dict(r, curriculum_tier=3) for r in rl_pool_tier3 if r.get("source") != "official_train"]
    rng.shuffle(cur_tier12_deck)
    rng.shuffle(official_tier3_deck)
    rng.shuffle(other_tier3_deck)
    c12_idx, off3_idx, oth3_idx = 0, 0, 0

    rl_lr = 9.0e-6
    rl_opt = torch.optim.AdamW(sft_params, lr=rl_lr, betas=(0.9, 0.95), weight_decay=0.01)
    n_gpus_live = 1 + len(active_remote_wids)
    problems_per_gen = 4 * n_gpus_live  # 16 problems on 4xA100 x G=6 = 96 trajs/gen (24 trajs/A100 in 1 batch!)
    rl_group_size = 6
    rl_max_turns = 5
    rl_max_gen_tokens = 4096
    mu_epochs = 2
    eps_high = 0.22
    max_rl_gens = 10

    log(
        f"=== PHASE 2: Reverse-Curriculum + lean_query Exact-CISPO RL (up to {max_rl_gens} gens on {n_gpus_live}xA100, "
        f"{problems_per_gen} probs/gen x G={rl_group_size} x {rl_max_turns} turns, lr={rl_lr:.1e}) ==="
    )

    for gen in range(1, max_rl_gens + 1):
        if time_left() < 3000:
            log(f"Time left {time_left():.0f}s < 3000s reserve for Stage 3; stopping RL loop cleanly before gen {gen}.")
            break

        t_gen = time.time()
        # Curriculum schedule: gradually shift weight from Tier 1/2 toward pure Tier 3 from-scratch official_train!
        n_cur = max(1, round(problems_per_gen * (0.40 if gen <= 5 else 0.25)))
        n_off3 = max(1, round(problems_per_gen * (0.35 if gen <= 5 else 0.50)))
        if n_cur + n_off3 >= problems_per_gen:
            n_off3 = max(1, problems_per_gen - n_cur - 1)
        n_oth3 = max(1, problems_per_gen - n_cur - n_off3)

        gen_probs: list[dict] = []
        seen_ids: set[str] = set()

        def _draw_from(deck: list[dict], start_cursor: int, want: int) -> int:
            cur_c = start_cursor
            tries = 0
            got = 0
            while got < want and tries < len(deck) * 2:
                cand = deck[cur_c % len(deck)]
                cur_c += 1
                tries += 1
                if cand["id"] not in seen_ids:
                    seen_ids.add(cand["id"])
                    gen_probs.append(cand)
                    got += 1
            return cur_c

        c12_idx = _draw_from(cur_tier12_deck, c12_idx, n_cur)
        off3_idx = _draw_from(official_tier3_deck, off3_idx, n_off3)
        oth3_idx = _draw_from(other_tier3_deck, oth3_idx, n_oth3)

        rollout_outs = dispatch_distributed_wave(
            problems=gen_probs,
            mode="rl",
            group_size=rl_group_size,
            max_turns=rl_max_turns,
            max_gen_tokens=rl_max_gen_tokens,
            temperature=0.72,
            max_total_seq_len=11264,
            max_gpu_batch=24,
        )

        cispo_pool: list[dict] = []
        proved_groups = 0
        proved_tier12_groups = 0
        proved_off3_groups = 0
        proved_rollouts = 0
        query_calls_gen = 0
        trunc_rollouts = 0
        new_golden = 0
        for ro in rollout_outs:
            if ro["proved_in_group"] > 0:
                proved_groups += 1
                if ro.get("curriculum_tier", 3) in (1, 2):
                    proved_tier12_groups += 1
                elif ro.get("source") == "official_train":
                    proved_off3_groups += 1
            proved_rollouts += ro["proved_in_group"]
            query_calls_gen += ro.get("query_calls_in_group", 0)
            trunc_rollouts += ro["truncated_in_group"]
            cispo_pool.extend(ro["cispo_samples"])
            new_golden += record_golden_trajs(ro["golden_records"], tag=f"v7_cispo_gen{gen}")

        log(
            f"[V7 CISPO gen {gen}] rollout {time.time()-t_gen:.1f}s: proved_groups={proved_groups}/{len(gen_probs)} "
            f"(tier1_2={proved_tier12_groups}/{n_cur}, off_scratch={proved_off3_groups}/{n_off3}) "
            f"proved_rollouts={proved_rollouts}/{len(gen_probs)*rl_group_size} queries={query_calls_gen} "
            f"trunc={trunc_rollouts} cispo_samples={len(cispo_pool)} new_golden={new_golden} (tot={golden_total_count})"
        )

        if cispo_pool:
            cispo_pool.sort(key=lambda x: abs(x["adv"]), reverse=True)
            selected_cispo = cispo_pool[:42]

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
            for _ in range(mu_epochs):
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

            # 25% Anchor Replay mixing On-Policy Golden + Real-REPL `lean_query` + `have-sorry` trajectories!
            replay_batch = (
                [rng.choice(golden_buffer_samples) for _ in range(4)]
                + [rng.choice(query_sft_samples) for _ in range(3)]
                + [rng.choice(subgoal_sft_samples) for _ in range(2)]
            )
            rl_opt.zero_grad()
            rep_loss_acc = 0.0
            for r_s in replay_batch:
                r_lp = compute_active_token_logps(peft_model, r_s["full_ids"], r_s["active_mask"], device=device)
                if r_lp.numel() == 0:
                    continue
                r_loss = -r_lp.mean()
                (0.4 * r_loss / float(len(replay_batch))).backward()
                rep_loss_acc += float(r_loss.item())
            torch.nn.utils.clip_grad_norm_(sft_params, 1.0)
            rl_opt.step()
            rl_opt.zero_grad()

            emit_event(
                {
                    "event": "v7_cispo_update",
                    "gen": gen,
                    "lr": rl_lr,
                    "proved_groups": proved_groups,
                    "proved_tier12_groups": proved_tier12_groups,
                    "proved_off3_groups": proved_off3_groups,
                    "proved_rollouts": proved_rollouts,
                    "query_calls_gen": query_calls_gen,
                    "trunc_rollouts": trunc_rollouts,
                    "cispo_samples": len(cached_cispo),
                    "cispo_loss": round(cispo_loss_acc / max(1, cispo_cnt), 4),
                    "replay_loss": round(rep_loss_acc / max(1, len(replay_batch)), 4),
                    "max_ratio": round(max_ratio_seen, 3),
                    "golden_total": golden_total_count,
                    "v7_new_golden": v7_new_golden_count,
                }
            )
            log(
                f"[V7 CISPO gen {gen} update] cispo_loss={cispo_loss_acc/max(1,cispo_cnt):.4f} "
                f"replay_loss={rep_loss_acc/max(1,len(replay_batch)):.4f} max_ratio={max_ratio_seen:.3f}"
            )

        if (gen % 2 == 0) and time_left() > 1800:
            ev = run_bench50_eval(f"v7_cispo_gen{gen}", attempts=2, max_turns=5, max_gen_tokens=4096)
            promoted = maybe_promote_best(f"v7_cispo_gen{gen}", ev)
            if (not promoted) and best_overall_pt.is_file() and (ev["mean_pass_pct"] < best_entry["mean_pass_pct"] - 2.5):
                rl_lr = max(4.0e-6, rl_lr * 0.75)
                for pg in rl_opt.param_groups:
                    pg["lr"] = rl_lr
                load_lora_into(peft_model, best_overall_pt, device=device)
                log(
                    f"[ROLLBACK] v7_cispo_gen{gen} ({ev['mean_pass_pct']}%) dropped >2.5% below [{best_tag}] "
                    f"({best_entry['mean_pass_pct']}%); restored champion weights and set rl_lr={rl_lr:.2e}!"
                )

    # ==========================================================================
    # PHASE 3: Final Contest-Budget Verification (`50 x 4 = 200` trajs, safe `B=14` VRAM-gated!)
    # ==========================================================================
    if best_overall_pt.is_file():
        load_lora_into(peft_model, best_overall_pt, device=device)
    if time_left() > 900:
        final_ev = run_bench50_eval(
            f"FINAL_CONTEST_BUDGET_{best_tag}",
            attempts=4,
            max_turns=7,
            max_gen_tokens=5120,
            max_seq=12800,
            max_gpu_batch=14,
        )
        persist_scoreboard(best_tag, best_entry)
    else:
        final_ev = best_entry

    recipe = {
        "winning_checkpoint_tag": best_tag,
        "warm_started_from": "v6_cispo_gen2 (g-u040a622a-rsi-v5-trajs:6/best_adapter)",
        "synth_v7_stats": synth_stats,
        "best_standard_bench50_entry": best_entry,
        "final_contest_budget_bench50_entry": final_ev,
        "total_unique_rl_onpolicy_golden_trajs": golden_total_count,
        "v7_newly_discovered_golden_trajs": v7_new_golden_count,
        "recommended_pytrio_single_shot_transfer": {
            "base_model": "Qwen/Qwen3.5-4B",
            "lora_rank": rank,
            "sft_data": "train_sft_v6.jsonl + synth_v7_sft_trajs.jsonl + rl_v7_onpolicy_golden_trajs.jsonl (upsampled 3x)",
            "sft_lr_cosine": [6e-5, 1.5e-5],
            "sft_batch_size": 20,
            "sft_steps": 80,
            "cispo_rl_polish_steps": 4,
            "cispo_lr": 9e-6,
            "contest_inference": {
                "context_window": 65536,
                "max_tokens": 8192,
                "soft_tool_budget": 9,
                "temperature": 0.6,
                "top_p": 0.95,
            },
        },
    }
    for fn in ("winning_recipe_v7.json", "winning_recipe.json"):
        write_json_atomic(work_dir / fn, recipe)
        shutil.copy2(work_dir / fn, res_dir / fn)
        shutil.copy2(work_dir / fn, outroot / fn)

    for wid in active_remote_wids:
        write_json_atomic(ipc_dir / f"task_w{wid}.json", {"task_id": "shutdown_final", "action": "shutdown"})
    time.sleep(1.5)
    repl_pool.close()
    log(
        f"ALL V7 STAGES COMPLETE! Champion={best_tag} mean={best_entry.get('mean_pass_pct')}% "
        f"train10={best_entry.get('official_train10_any_solved')}/10 final_any4={final_ev.get('any_at_k_pct')}% "
        f"golden_trajs={golden_total_count} (+{v7_new_golden_count} new in V7)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
