"""Master V9: Zero-Leak Hard-Mathlib Stratified Distillation + Lean 4.36.0 Verification + Clean Zero-Query-Reward CISPO RL.

Root-cause fix identified from domain audit (2026-12-24):
  - `official_train` (n=303) avg proof = 1,401 chars with omega=51%, Finset=30%, calc=25%,
    induction=22%, Set.=17%, Complex.=4.6%, Polynomial=4.0%, Nat.Prime=3.3%, ZMod=2.6%, Matrix=2.0%.
  - `sft_v6` external subset (n=574) had Polynomial=0%, ZMod=0%, Matrix=0.3%, Nat.Prime=0.5%,
    Set.=1.4%, Finset=1.6%, calc=2.8%, induction=4.2%, while linarith=73.9%!
  - V9 verifies 1,800 zero-leak Hard-Mathlib Goedel proofs directly on Lean 4.36.0 + Mathlib v4.36.0,
    synthesizes real-REPL `have ... := by sorry` subgoal trajectories + Tier 1/2 reverse-curriculum states,
    runs balanced low-LR cosine SFT (eval @ step 24 & 48, strict rollback guard), then optional clean
    zero-query-reward CISPO RL, and ends with FINAL_CONTEST_BUDGET eval within deadline.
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
from v9_verify_hard_goedel import verify_and_build_v9_hard_goedel  # noqa: E402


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


def extract_stmt_from_record(r: dict) -> str:
    st = str(r.get("statement") or "")
    if st:
        return st
    for m in r.get("messages", []):
        if m.get("role") == "user" and "```lean" in (m.get("content") or ""):
            return m["content"].split("```lean", 1)[1].split("```", 1)[0].strip()
    return ""


def main() -> int:
    t_job_start = float(os.environ.get("JOB_START_EPOCH", str(time.time())))
    deadline = float(os.environ.get("JOB_DEADLINE", str(t_job_start + 18000)))
    num_workers = int(os.environ.get("NUM_WORKERS", "1"))
    outroot = Path(os.environ.get("OUTROOT", "/trisol/output"))
    res_dir = Path(os.environ.get("RESULTS_DIR", str(outroot / "results")))
    traj_dir = Path(os.environ.get("TRAJ_DIR", str(outroot / "trajs")))
    work_dir = Path(os.environ.get("WORK_DIR", "/tmp/rsi_v9_work"))
    ipc_dir = Path(os.environ["IPC_DIR"])
    model_dir = Path(os.environ["MODEL_PATH_FILE"]).read_text(encoding="utf-8").strip()
    init_adapter_dir = os.environ.get("INIT_ADAPTER_DIR", "").strip() or None
    v7_golden_gz = Path(os.environ["V7_GOLDEN_GZ"])
    v7_synth_gz = Path(os.environ["V7_SYNTH_GZ"])
    rank = int(os.environ.get("LORA_RANK", "24"))
    skip_final_contest = os.environ.get("SKIP_FINAL_CONTEST", "0") == "1"

    for d in (res_dir, traj_dir, work_dir, ipc_dir):
        d.mkdir(parents=True, exist_ok=True)

    def time_left() -> float:
        return deadline - time.time()

    def log(msg: str) -> None:
        print(f"[MASTER-V9 +{time.time()-t_job_start:7.1f}s left={time_left():6.0f}s] {msg}", flush=True)

    events_path = work_dir / "events.jsonl"
    golden_path = traj_dir / "rl_v9_onpolicy_golden_trajs.jsonl"
    golden_gz_res = res_dir / "rl_v9_onpolicy_golden_trajs.jsonl.gz"

    def emit_event(ev: dict) -> None:
        ev["elapsed_s"] = round(time.time() - t_job_start, 1)
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        shutil.copy2(events_path, res_dir / "events.jsonl")

    random.seed(2026)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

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

    # 1. Load mounted V7 champion assets (+ V8 124 golden proofs if mounted) — zero proactive spam!
    v8_golden_env = os.environ.get("V8_GOLDEN_GZ", "").strip()
    golden_src_path = Path(v8_golden_env) if (v8_golden_env and Path(v8_golden_env).is_file()) else v7_golden_gz
    with gzip.open(golden_src_path, "rt", encoding="utf-8") as f:
        v7_golden_raw = [json.loads(ln) for ln in f if ln.strip()]
    with gzip.open(v7_synth_gz, "rt", encoding="utf-8") as f:
        v7_synth_raw = [json.loads(ln) for ln in f if ln.strip()]
    reactive_query_raw = [r for r in v7_synth_raw if r.get("source") == "v7_real_lean_query_error_repair"]
    subgoal_sft_raw = [r for r in v7_synth_raw if "have_sorry" in str(r.get("source", ""))]
    dropped_proactive = sum(1 for r in v7_synth_raw if r.get("source") == "v7_real_lean_query_proactive")
    log(
        f"Loaded assets ({golden_src_path.name}): golden={len(v7_golden_raw)}, reactive_query={len(reactive_query_raw)}, "
        f"subgoal_sorry={len(subgoal_sft_raw)}, DROPPED_proactive={dropped_proactive}"
    )

    # 2. Verify all 1,800 zero-leak Hard-Mathlib Goedel proofs directly on Lean 4.36.0 + Mathlib v4.36.0!
    hg_cand_path = PKG_DIR / "hard_goedel_candidates_v9.jsonl.gz"
    with gzip.open(hg_cand_path, "rt", encoding="utf-8") as f:
        hg_candidates = [json.loads(ln) for ln in f if ln.strip()]
    assert not any(str(r["id"]) in eval50_id_set or norm_stmt(r["statement"]) in eval50_sig_set for r in hg_candidates)
    repl_verify_pool_sz = int(os.environ.get("V9_VERIFY_POOL", "12"))
    log(f"Verifying {len(hg_candidates)} zero-leak Hard-Mathlib candidates on Lean 4.36.0 (pool={repl_verify_pool_sz})...")
    hg_bundle = verify_and_build_v9_hard_goedel(
        candidates=hg_candidates,
        system_prompt=system_prompt,
        forbidden_ids=eval50_id_set,
        tc_dir=tc_dir,
        repl_bin=os.environ["REPL_BIN"],
        mathlib_ws=os.environ["MATHLIB_WS"],
        pool_size=repl_verify_pool_sz,
        timeout_s=22.0,
    )
    hg_direct_raw = hg_bundle["direct_sft"]
    hg_subgoal_raw = hg_bundle["subgoal_sft"]
    hg_cur_states = hg_bundle["curriculum_states"]
    log(f"HARD_GOEDEL_VERIFIED: {json.dumps(hg_bundle['stats'], ensure_ascii=False)}")
    assert len(hg_direct_raw) >= 50, f"Too few verified Hard-Mathlib proofs: {len(hg_direct_raw)}"

    # Save verified Hard-Mathlib assets immediately to OUTROOT + RESULTS_DIR
    for fname, rows in (
        ("hard_goedel_verified_direct_v9.jsonl.gz", hg_direct_raw),
        ("hard_goedel_verified_subgoal_v9.jsonl.gz", hg_subgoal_raw),
    ):
        wp = work_dir / fname
        with gzip.open(wp, "wt", encoding="utf-8") as gf:
            for r in rows:
                gf.write(json.dumps(r, ensure_ascii=False) + "\n")
        shutil.copy2(wp, res_dir / fname)
        shutil.copy2(wp, outroot / fname)
    write_json_atomic(work_dir / "hard_goedel_verify_stats_v9.json", hg_bundle["stats"])
    shutil.copy2(work_dir / "hard_goedel_verify_stats_v9.json", res_dir / "hard_goedel_verify_stats_v9.json")
    shutil.copy2(work_dir / "hard_goedel_verify_stats_v9.json", outroot / "hard_goedel_verify_stats_v9.json")

    # 3. Synthesize Reverse-Curriculum Tier 1/2 states from held-in official_train (292)
    with gzip.open(PKG_DIR / "held_in_official_293.jsonl.gz", "rt", encoding="utf-8") as f:
        held_in_292 = [json.loads(ln) for ln in f if ln.strip()]
    assert not any(str(r["id"]) in eval50_id_set or norm_stmt(r["statement"]) in eval50_sig_set for r in held_in_292)
    log(f"Building Reverse-Curriculum Tier 1/2 states across {len(held_in_292)} held-in official_train tasks...")
    cur_bundle = synthesize_v7_official_assets(
        held_in_rows=held_in_292,
        system_prompt=system_prompt,
        eval50_ids=eval50_id_set,
        tc_dir=tc_dir,
        repl_bin=os.environ["REPL_BIN"],
        mathlib_ws=os.environ["MATHLIB_WS"],
        pool_size=min(12, max(4, repl_verify_pool_sz)),
    )
    curriculum_rl_states = list(cur_bundle["curriculum_states"]) + list(hg_cur_states)
    log(
        f"CURRICULUM_READY: official={len(cur_bundle['curriculum_states'])} + "
        f"hard_goedel={len(hg_cur_states)} -> total={len(curriculum_rl_states)}"
    )

    # 4. Load Qwen/Qwen3.5-4B warm-started from V7 champion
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
    assert init_adapter_dir is not None and warm_info.get("warm_loaded") is True
    assert float(warm_info.get("lora_b_norm_sum", 0.0)) > 0.1

    # Preflight #2: Left-pad + curriculum parity + LoRA grads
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
    pf_outs = generate_left_padded_batch(peft_model, tokenizer, [p_short, p_long, p_cur], max_new_tokens=16, temperature=0.7, device=device)
    g_short, g_long, g_cur = pf_outs[0], pf_outs[1], pf_outs[2]
    peft_model.eval()
    with torch.no_grad():
        tr_s = compute_active_token_logps(peft_model, p_short + g_short["ids"], ([False] * len(p_short)) + ([True] * len(g_short["ids"])), device=device)
        tr_c = compute_active_token_logps(peft_model, p_cur + g_cur["ids"], ([False] * len(p_cur)) + ([True] * len(g_cur["ids"])), device=device)
    d_s = float((tr_s - torch.tensor(g_short["logps"], device=device)).abs().mean().item()) if tr_s.numel() else 0.0
    d_c = float((tr_c - torch.tensor(g_cur["logps"], device=device)).abs().mean().item()) if tr_c.numel() else 0.0
    peft_model.train()
    g_params = [p for p in peft_model.parameters() if p.requires_grad]
    (-compute_active_token_logps(peft_model, p_short + g_short["ids"], ([False] * len(p_short)) + ([True] * len(g_short["ids"])), device=device).mean()).backward()
    gn_pf = float(torch.nn.utils.clip_grad_norm_(g_params, 1.0).item())
    for p in g_params:
        p.grad = None
    assert d_s < 0.05 and d_c < 0.05 and gn_pf > 1e-4, f"Preflight failed: d_s={d_s} d_c={d_c} gn={gn_pf}"
    log(f"PREFLIGHT #2 PASS: short={d_s:.5f} cur={d_c:.5f} deltanet_grad={gn_pf:.3f}")

    # Wait for remote workers (if num_workers > 1)
    active_remote_wids: list[int] = []
    if num_workers > 1:
        t_wait = time.time()
        while time.time() - t_wait < 480:
            ready = []
            for wid in range(1, num_workers):
                rp = ipc_dir / f"ready_w{wid}.json"
                if rp.is_file():
                    ready.append(wid)
            if len(ready) == num_workers - 1:
                active_remote_wids = ready
                break
            time.sleep(2.0)
        if not active_remote_wids:
            active_remote_wids = [wid for wid in range(1, num_workers) if (ipc_dir / f"ready_w{wid}.json").is_file()]
    log(f"Cluster workers active: Master(W0) + Remote={active_remote_wids} (total={1+len(active_remote_wids)}xA100)")

    # 5. Tokenize ALL clean V9 pools (0-leak checked!)
    with gzip.open(PKG_DIR / "sft_v6.jsonl.gz", "rt", encoding="utf-8") as f:
        sft_v6_raw = [json.loads(ln) for ln in f if ln.strip()]
    with gzip.open(PKG_DIR / "rl_pool_v6.jsonl.gz", "rt", encoding="utf-8") as f:
        rl_pool_tier3 = [json.loads(ln) for ln in f if ln.strip() and str(json.loads(ln)["id"]) not in eval50_id_set]

    def tokenize_list(raw_list: list[dict]) -> list[dict]:
        out = []
        for r in raw_list:
            st = extract_stmt_from_record(r)
            if st and norm_stmt(st) in eval50_sig_set:
                continue
            s = build_sft_masked_sample(tokenizer, r["messages"], tools_all, max_len=10240, preserve_thinking=True)
            if s is not None:
                s["is_multiturn"] = int(r.get("num_turns", 1)) >= 2
                s["tags"] = r.get("tags", [])
                out.append(s)
        return out

    hg_direct_samples = tokenize_list(hg_direct_raw)
    hg_subgoal_samples = tokenize_list(hg_subgoal_raw)
    golden_sft_samples = tokenize_list(v7_golden_raw)
    reactive_q_samples = tokenize_list(reactive_query_raw)
    subgoal_samples = tokenize_list(subgoal_sft_raw)
    sft_v6_mt = [s for s in tokenize_list(sft_v6_raw) if s["is_multiturn"]]
    assert hg_direct_samples and golden_sft_samples and reactive_q_samples and subgoal_samples and sft_v6_mt
    log(
        f"Tokenized V9 pools (0-leak): hg_direct={len(hg_direct_samples)}, hg_subgoal={len(hg_subgoal_samples)}, "
        f"golden={len(golden_sft_samples)}, reactive_q={len(reactive_q_samples)}, "
        f"subgoal_off={len(subgoal_samples)}, sft_v6_mt={len(sft_v6_mt)}"
    )

    # Stratified sampler for Hard-Mathlib direct proofs so rare domains (Polynomial/ZMod/Matrix/etc.) get upsampled cleanly!
    rare_tags = {"Polynomial", "ZMod", "Matrix", "Nat.Prime", "Continuous", "calc", "Complex."}
    hg_rare_pool = [s for s in hg_direct_samples if any(t in rare_tags for t in s.get("tags", []))]
    hg_common_pool = [s for s in hg_direct_samples if s not in hg_rare_pool]
    log(f"Hard-Mathlib split: rare_domain={len(hg_rare_pool)}, finset_ind_omega_set={len(hg_common_pool)}")

    lora_sync_pt = ipc_dir / "lora_sync.pt"
    golden_buffer_samples: list[dict] = list(golden_sft_samples)
    golden_total_count = 0
    v9_new_golden_count = 0
    seen_golden_keys: set[str] = set()

    def record_golden_trajs(records: list[dict], tag: str, is_seed: bool = False) -> int:
        nonlocal golden_total_count, v9_new_golden_count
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
                    v9_new_golden_count += 1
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
            shutil.copy2(golden_gz_res, outroot / "rl_v9_onpolicy_golden_trajs.jsonl.gz")
            g_stats = {
                "total_unique_golden_trajectories": golden_total_count,
                "v7_seeded_golden": len(v7_golden_raw),
                "v9_newly_discovered_golden": v9_new_golden_count,
                "last_tag": tag,
            }
            write_json_atomic(work_dir / "golden_stats.json", g_stats)
            shutil.copy2(work_dir / "golden_stats.json", res_dir / "golden_stats.json")
            shutil.copy2(work_dir / "golden_stats.json", outroot / "golden_stats.json")
        return added

    record_golden_trajs(v7_golden_raw, tag="v7_seed", is_seed=True)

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
        tid = f"wave_v9_{wave_seq}_{mode}"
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
                "sft_v4_pytrio": {"mean_pass_pct": 20.0, "official_train10_any_solved": 0, "minif2f_val40_mean_pct": 25.0},
                "v7_v8_champion_5turn_4k": {"mean_pass_pct": 35.0, "official_train10_any_solved": 1, "minif2f_val40_mean_pct": 42.5},
                "v7_final_contest_budget_50x4": {"mean_pass_pct": 33.0, "official_train10_any_solved": 1, "minif2f_val40_mean_pct": 40.62},
            },
            "best_tag": best_tag,
            "best_entry": best_entry,
            "hard_goedel_stats": hg_bundle["stats"],
            "total_golden_onpolicy_trajs": golden_total_count,
            "v9_newly_discovered_golden_trajs": v9_new_golden_count,
            "runs": scoreboard,
        }
        for fn in ("ablation_scoreboard_v9.json", "ablation_scoreboard.json"):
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
        assert len(outs) == len(bench_eval50), f"Incomplete bench_eval50 [{tag}]: {len(outs)}/{len(bench_eval50)}"
        n_tasks = len(outs)
        t10 = [r for r in outs if r["eval_split"] == "official_train10"]
        v40 = [r for r in outs if r["eval_split"] == "minif2f_val40"]
        tot_att = sum(r["attempts"] for r in outs)
        tot_q = sum(r.get("query_calls", 0) for r in outs)
        t10_solved_ids = sorted(r["id"] for r in t10 if r["any_solved"] > 0)

        entry = {
            "tag": tag,
            "attempts_per_task": attempts,
            "max_turns": max_turns,
            "max_gen_tokens": max_gen_tokens,
            "tasks_evaluated": n_tasks,
            "mean_pass_pct": round(100.0 * sum(r["mean_score"] for r in outs) / n_tasks, 2),
            "pass_at_1_pct": round(100.0 * sum(r["pass_at_1"] for r in outs) / n_tasks, 2),
            "any_at_k_pct": round(100.0 * sum(r["any_solved"] for r in outs) / n_tasks, 2),
            "official_train10_mean_pct": round(100.0 * sum(r["mean_score"] for r in t10) / max(1, len(t10)), 2),
            "official_train10_any_solved": int(sum(r["any_solved"] for r in t10)),
            "official_train10_solved_ids": t10_solved_ids,
            "minif2f_val40_mean_pct": round(100.0 * sum(r["mean_score"] for r in v40) / max(1, len(v40)), 2),
            "minif2f_val40_any_solved": int(sum(r["any_solved"] for r in v40)),
            "lean_query_calls_total": int(tot_q),
            "truncation_rate_pct": round(100.0 * sum(r["truncated_attempts"] for r in outs) / max(1, tot_att), 2),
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
        # Stronger weight on official_train10 breakthrough (V9 primary objective)
        return (
            float(e.get("mean_pass_pct", 0.0)) + 1.5 * float(e.get("official_train10_any_solved", 0)),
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
                f">>> NEW V9 CHAMPION [{tag}]: mean={entry['mean_pass_pct']}% any={entry['any_at_k_pct']}% "
                f"train10={entry['official_train10_mean_pct']}% ({entry['official_train10_any_solved']}/10)!"
            )
            persist_scoreboard(best_tag, best_entry)
            return True
        persist_scoreboard(best_tag, best_entry)
        return False

    # PHASE 0: Baseline check of warm-started V7 champion
    ev_init = run_bench50_eval("v9_init_v7_champion", attempts=2, max_turns=5, max_gen_tokens=4096)
    maybe_promote_best("v9_init_v7_champion", ev_init)

    # PHASE 1: Balanced Hard-Mathlib Stratified Cosine SFT (48 steps x bs=16, lr=1.2e-5 -> 2.0e-6)
    rng = random.Random(2026)
    sft_params = [p for p in peft_model.parameters() if p.requires_grad]
    sft_steps = 48
    sft_base_lr = 1.2e-5
    sft_min_lr = 2.0e-6
    sft_opt = torch.optim.AdamW(sft_params, lr=sft_base_lr, betas=(0.9, 0.95), weight_decay=0.01)

    def sample_hg_direct(n: int) -> list[dict]:
        out = []
        for _ in range(n):
            if hg_rare_pool and hg_common_pool:
                out.append(rng.choice(hg_rare_pool) if rng.random() < 0.45 else rng.choice(hg_common_pool))
            else:
                out.append(rng.choice(hg_direct_samples))
        return out

    log(f"=== PHASE 1: Hard-Mathlib Stratified SFT ({sft_steps} steps x bs=16, lr={sft_base_lr:.1e}->{sft_min_lr:.1e}) ===")
    for step in range(1, sft_steps + 1):
        t_st = time.time()
        prog = (step - 1) / max(1, sft_steps - 1)
        cur_lr = sft_min_lr + 0.5 * (sft_base_lr - sft_min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in sft_opt.param_groups:
            pg["lr"] = cur_lr

        hg_sub_draw = (
            [rng.choice(hg_subgoal_samples) for _ in range(2)]
            if hg_subgoal_samples
            else [rng.choice(subgoal_samples) for _ in range(2)]
        )
        batch_samples = (
            sample_hg_direct(6)
            + hg_sub_draw
            + [rng.choice(sft_v6_mt) for _ in range(3)]
            + [rng.choice(reactive_q_samples) for _ in range(2)]
            + [rng.choice(subgoal_samples) for _ in range(2)]
            + [rng.choice(golden_buffer_samples) for _ in range(1)]
        )
        rng.shuffle(batch_samples)
        peft_model.train()
        sft_opt.zero_grad()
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
        sft_opt.step()
        sft_opt.zero_grad()
        if step == 1 or step % 8 == 0 or step == sft_steps:
            log(f"[V9 SFT {step}/{sft_steps}] lr={cur_lr:.2e} loss={loss_sum/len(batch_samples):.4f} act_toks={tok_sum} gnorm={gn:.3f} ({time.time()-t_st:.1f}s)")

        if step in (24, 48):
            ev_sft = run_bench50_eval(f"v9_hard_mathlib_sft_step{step}", attempts=2, max_turns=5, max_gen_tokens=4096)
            promoted = maybe_promote_best(f"v9_hard_mathlib_sft_step{step}", ev_sft)
            if step == 48 and (not promoted) and ev_sft["mean_pass_pct"] < best_entry["mean_pass_pct"] - 1.5 and best_overall_pt.is_file():
                load_lora_into(peft_model, best_overall_pt, device=device)
                log(f"[SFT Guard] v9_hard_mathlib_sft_step48 dropped >1.5% below {best_tag}; restored {best_tag} before Phase 2 RL.")

    # PHASE 2: Clean Zero-Query-Reward Reverse-Curriculum Exact-CISPO RL (Hard-Mathlib + official_train)
    cur_tier12_deck = list(curriculum_rl_states)
    official_tier3_deck = [dict(r, curriculum_tier=3) for r in rl_pool_tier3 if r.get("source") == "official_train"]
    hg_tier3_deck = [
        {
            "id": r["id"],
            "source": "hard_goedel_v9",
            "curriculum_tier": 3,
            "statement": r["statement"],
            "statement_zh": "",
        }
        for r in hg_direct_raw
    ]
    rng.shuffle(cur_tier12_deck)
    rng.shuffle(official_tier3_deck)
    rng.shuffle(hg_tier3_deck)
    c12_idx, off3_idx, hg3_idx = 0, 0, 0

    rl_lr = 5.0e-6
    rl_opt = torch.optim.AdamW(sft_params, lr=rl_lr, betas=(0.9, 0.95), weight_decay=0.01)
    n_gpus_live = 1 + len(active_remote_wids)
    problems_per_gen = max(4, 4 * n_gpus_live)
    rl_group_size = 6
    mu_epochs = 2
    eps_high = 0.20
    max_rl_gens = 6
    stage3_reserve = 900 if skip_final_contest else 5600

    log(f"=== PHASE 2: V9 Clean Zero-Query-Reward Exact-CISPO RL (up to {max_rl_gens} gens, {n_gpus_live}xA100, lr={rl_lr:.1e}, reserve={stage3_reserve}s) ===")
    for gen in range(1, max_rl_gens + 1):
        if time_left() < stage3_reserve:
            log(f"Time left {time_left():.0f}s < {stage3_reserve}s reserve for Stage 3; stopping RL cleanly before gen {gen}.")
            break
        t_gen = time.time()
        n_cur = max(1, round(problems_per_gen * 0.40))
        n_off3 = max(1, round(problems_per_gen * 0.35))
        n_hg3 = max(1, problems_per_gen - n_cur - n_off3)

        gen_probs: list[dict] = []
        seen_ids: set[str] = set()

        def _draw_from(deck: list[dict], start_cursor: int, want: int) -> int:
            cur_c = start_cursor
            tries = 0
            got = 0
            while deck and got < want and tries < len(deck) * 2:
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
        hg3_idx = _draw_from(hg_tier3_deck, hg3_idx, n_hg3)

        rollout_outs = dispatch_distributed_wave(
            problems=gen_probs,
            mode="rl",
            group_size=rl_group_size,
            max_turns=5,
            max_gen_tokens=4096,
            temperature=0.70,
            max_total_seq_len=11264,
            max_gpu_batch=24,
        )

        cispo_pool: list[dict] = []
        proved_groups = proved_tier12 = proved_off3 = proved_rollouts = query_calls_gen = trunc_rollouts = new_golden = 0
        for ro in rollout_outs:
            if ro["proved_in_group"] > 0:
                proved_groups += 1
                if ro.get("curriculum_tier", 3) in (1, 2):
                    proved_tier12 += 1
                elif ro.get("source") == "official_train":
                    proved_off3 += 1
            proved_rollouts += ro["proved_in_group"]
            query_calls_gen += ro.get("query_calls_in_group", 0)
            trunc_rollouts += ro["truncated_in_group"]
            cispo_pool.extend(ro["cispo_samples"])
            new_golden += record_golden_trajs(ro["golden_records"], tag=f"v9_cispo_gen{gen}")

        log(
            f"[V9 CISPO gen {gen}] {time.time()-t_gen:.1f}s: proved_groups={proved_groups}/{len(gen_probs)} "
            f"(tier1_2={proved_tier12}/{n_cur}, off_scratch={proved_off3}/{n_off3}) "
            f"proved={proved_rollouts}/{len(gen_probs)*rl_group_size} queries={query_calls_gen} "
            f"trunc={trunc_rollouts} cispo={len(cispo_pool)} new_golden={new_golden} (tot={golden_total_count})"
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

            replay_batch = (
                sample_hg_direct(3)
                + [rng.choice(golden_buffer_samples) for _ in range(2)]
                + [rng.choice(subgoal_samples) for _ in range(2)]
                + [rng.choice(reactive_q_samples) for _ in range(1)]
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
            log(f"[V9 CISPO gen {gen} update] cispo_loss={cispo_loss_acc/max(1,cispo_cnt):.4f} replay={rep_loss_acc/len(replay_batch):.4f} max_ratio={max_ratio_seen:.3f}")

        if (gen % 2 == 0) and time_left() > stage3_reserve + 900:
            ev = run_bench50_eval(f"v9_cispo_gen{gen}", attempts=2, max_turns=5, max_gen_tokens=4096)
            promoted = maybe_promote_best(f"v9_cispo_gen{gen}", ev)
            if (not promoted) and best_overall_pt.is_file() and (ev["mean_pass_pct"] < best_entry["mean_pass_pct"] - 2.5):
                rl_lr = max(2.5e-6, rl_lr * 0.75)
                for pg in rl_opt.param_groups:
                    pg["lr"] = rl_lr
                load_lora_into(peft_model, best_overall_pt, device=device)
                log(f"[ROLLBACK] v9_cispo_gen{gen} ({ev['mean_pass_pct']}%) dropped >2.5% below [{best_tag}]; restored & lr={rl_lr:.2e}!")

    # PHASE 3: Final Contest-Budget Eval (`50x4`, `B=13`, verified `37.59 GiB / 80 GiB`)
    if best_overall_pt.is_file():
        load_lora_into(peft_model, best_overall_pt, device=device)
    if (not skip_final_contest) and time_left() > 4800:
        final_ev = run_bench50_eval(
            f"FINAL_CONTEST_BUDGET_{best_tag}",
            attempts=4,
            max_turns=7,
            max_gen_tokens=5120,
            max_seq=12800,
            max_gpu_batch=13,
        )
        persist_scoreboard(best_tag, best_entry)
    else:
        final_ev = best_entry

    # Explicitly guarantee `best_adapter/` is saved & synced at exit
    ad_dir = outroot / "best_adapter"
    ad_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(ad_dir))

    recipe = {
        "winning_checkpoint_tag": best_tag,
        "warm_started_from": "v7_bridge_sft_step24 (g-u040a622a-rsi-v5-trajs:7/best_adapter)",
        "best_standard_bench50_entry": best_entry,
        "final_contest_budget_bench50_entry": final_ev,
        "hard_goedel_verify_stats": hg_bundle["stats"],
        "total_unique_rl_onpolicy_golden_trajs": golden_total_count,
        "v9_newly_discovered_golden_trajs": v9_new_golden_count,
    }
    for fn in ("winning_recipe_v9.json", "winning_recipe.json"):
        write_json_atomic(work_dir / fn, recipe)
        shutil.copy2(work_dir / fn, res_dir / fn)
        shutil.copy2(work_dir / fn, outroot / fn)

    for wid in active_remote_wids:
        write_json_atomic(ipc_dir / f"task_w{wid}.json", {"task_id": "shutdown_final", "action": "shutdown"})
    time.sleep(1.5)
    repl_pool.close()
    log(
        f"ALL V9 STAGES COMPLETE! Champion={best_tag} mean={best_entry.get('mean_pass_pct')}% "
        f"train10={best_entry.get('official_train10_any_solved')}/10 final_any4={final_ev.get('any_at_k_pct')}% "
        f"hg_verified={len(hg_direct_raw)} golden_trajs={golden_total_count} (+{v9_new_golden_count} new in V9)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
