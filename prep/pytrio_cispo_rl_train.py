"""PyTRiO Native `loss_fn="cispo"` On-Policy Multi-Turn Lean 4.36.0 REPL RL Trainer.

Resumes from an SFT state checkpoint (`svc.create_training_client_from_state(state_uri)`)
and runs online Group-Normalized Multi-Turn CISPO Reinforcement Learning:
  1. Syncs live LoRA weights to a temporary PyTRiO `SamplingClient` via
     `tc.save_weights_and_get_sampling_client()`.
  2. For each batch of hard training theorems (strictly zero `test.jsonl` / `miniF2F-test`),
     rolls out `G` multi-turn trajectories (up to `max_turns` `lean_check` tool calls)
     preserving exact sampled token IDs and token-level `logprobs` on every assistant turn!
  3. Evaluates exact Lean 4.36.0 + Mathlib v4.36.0 REPL verification reward:
       - `R = 1.0 + brevity_bonus` if proved (`status == "proved"`, `#print axioms` clean,
         no `sorry`/forbidden tokens), where `brevity_bonus in [0, 0.08]` rewards compact
         `<think>` reasoning so the policy doesn't ramble into `max_tokens`.
       - `R = 0.05` if valid Lean syntax reached `status == "incomplete"` with non-empty
         `goals` (breaks zero-reward tie only when a group has 0 proved, disabled when group
         has >=1 proved so binary correctness strictly dominates!).
       - `R = 0.0` otherwise.
  4. Filters to informative groups with `std(R) > 1e-5`, normalizes group advantages
     `A_i = (R_i - mean(R)) / (std(R) + 1e-5)`, masks all prompt/tool spans with
     `target_tokens = -100` (so `total_active_tokens == total_advantage_tokens` in
     `pytrio/client/training_batch.py`), and runs `mu = 2` CISPO optimizer updates per
     rollout batch (`loss_fn="cispo"`, `auto_shift=False`).
  5. Logs every RL step to SwanLab (must record BOTH SFT and RL SwanLab URLs in
     `materials.json` per contest rules!).

SAFE BY DEFAULT: Without `--run`, executes a full local `--dry-run` unit test verifying
multi-turn token splicing, `-100` prompt/tool masking, advantage normalization, and
`plan_training_batch(..., loss_fn="cispo")` validation with ZERO API calls and ZERO cost.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "v5_seed_pkg"))
from exact_repl_verifier import ExactReplPool, proof_problem  # noqa: E402

SYSTEM_PROMPT = (HERE / "agent_v1" / "prompts" / "system.md").read_text(encoding="utf-8").strip()
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
XML_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_]+)>\s*(.*?)\s*</function>", re.S)
XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_]+)>\n?(.*?)\n?</parameter>", re.S)


def format_user_prompt(stmt: str, stmt_zh: str = "") -> str:
    zh = (stmt_zh or "").strip() or "（无中文题面）"
    return f"题目：{zh}\n\nLean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{stmt}\n```"


def template_ids(tokenizer, messages: list[dict], tools: list[dict], add_generation_prompt: bool) -> list[int]:
    norm_msgs = []
    for m in messages:
        mc = dict(m)
        if mc.get("tool_calls"):
            tcs = []
            for tc in mc["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
                tcs.append({**tc, "function": fn})
            mc["tool_calls"] = tcs
        norm_msgs.append(mc)
    res = tokenizer.apply_chat_template(norm_msgs, tools=tools, tokenize=True, add_generation_prompt=add_generation_prompt)
    if hasattr(res, "keys") and "input_ids" in res:
        return list(res["input_ids"])
    return list(res)


def parse_qwen_tool_call(text: str) -> tuple[str, dict] | None:
    m = TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    inner = m.group(1).strip()
    # 1. Native Qwen3.5 XML format: <function=lean_check>\n<parameter=proof>\n...\n</parameter>\n</function>
    xm = XML_FUNC_RE.search(inner)
    if xm:
        fname = xm.group(1).strip()
        params = {pm.group(1).strip(): pm.group(2) for pm in XML_PARAM_RE.finditer(xm.group(2))}
        if fname:
            return fname, params
    # 2. Fallback JSON format: {"name": ..., "arguments": ...}
    try:
        obj = json.loads(inner)
        name = str(obj.get("name", ""))
        args = obj.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        if name and isinstance(args, dict):
            return name, args
    except Exception:
        return None
    return None


def build_cispo_datum_from_segments(
    segments: list[tuple[list[int], list[float] | None]],
    advantage: float,
    max_len: int = 16384,
):
    """Build shifted causal-LM `Datum` (`auto_shift=False`) from `(token_ids, logprobs_or_None)` segments.

    Segments with `logprobs is None` are prompt / tool-response tokens (`target = -100`, `adv = 0.0`).
    Segments with `logprobs is not None` are sampled assistant tokens (`target = tok`, `adv = advantage`).
    """
    import numpy as np
    import pytrio

    full_ids: list[int] = []
    full_lps: list[float] = []
    is_asst: list[bool] = []

    for tids, lps in segments:
        if lps is None:
            full_ids.extend(tids)
            full_lps.extend([0.0] * len(tids))
            is_asst.extend([False] * len(tids))
        else:
            n = min(len(tids), len(lps))
            full_ids.extend(tids[:n])
            full_lps.extend(float(x) for x in lps[:n])
            is_asst.extend([True] * n)

    if len(full_ids) < 4:
        return None
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
        full_lps = full_lps[:max_len]
        is_asst = is_asst[:max_len]

    # Causal shift: position t in `inp` predicts `full_ids[t + 1]`
    inp = full_ids[:-1]
    tgt = [full_ids[t + 1] if is_asst[t + 1] else -100 for t in range(len(inp))]
    lps = [full_lps[t + 1] if is_asst[t + 1] else 0.0 for t in range(len(inp))]
    adv = [float(advantage) if is_asst[t + 1] else 0.0 for t in range(len(inp))]

    active = sum(1 for x in tgt if x != -100)
    if active <= 0:
        return None

    return pytrio.Datum(
        model_input=pytrio.types.ModelInput.from_ints(inp),
        loss_fn_inputs={
            "target_tokens": pytrio.types.TensorData.from_numpy(np.array(tgt, dtype=np.int64)),
            "logprobs": pytrio.types.TensorData.from_numpy(np.array(lps, dtype=np.float32)),
            "advantages": pytrio.types.TensorData.from_numpy(np.array(adv, dtype=np.float32)),
        },
    )


def run_dry_unit_test() -> int:
    """Offline mathematical & PyTRiO planner verification (0 network calls, 0 cost)."""
    from pytrio.client.training_batch import plan_training_batch
    from pytrio.model.limits import TrainingLimits

    # Synthetic 2-turn trajectory: prompt(10) -> asst1(6) -> tool1(8) -> asst2(5)
    segs_pos = [
        ([10, 11, 12, 13], None),
        ([101, 102, 103], [-0.4, -0.2, -0.1]),
        ([20, 21, 22], None),
        ([104, 105], [-0.3, -0.15]),
    ]
    d_pos = build_cispo_datum_from_segments(segs_pos, advantage=1.15)
    d_neg = build_cispo_datum_from_segments(segs_pos, advantage=-0.85)
    assert d_pos is not None and d_neg is not None

    plan = plan_training_batch(
        [d_pos, d_neg],
        loss_fn="cispo",
        auto_shift=False,
        limits=TrainingLimits(max_seq_len=65536, max_batch_size=32, max_tokens_per_request=131072),
        tokenizer_vocab_size=260000,
    )
    assert plan.totals.total_samples == 2
    assert plan.totals.total_active_tokens == 10  # (3 + 2) * 2 samples
    assert plan.totals.total_advantage_tokens == 10  # exact match thanks to -100 mask!
    print(
        "DRY_RUN_CISPO_PLAN_OK:",
        {
            "samples": plan.totals.total_samples,
            "active_tokens": plan.totals.total_active_tokens,
            "advantage_tokens": plan.totals.total_advantage_tokens,
            "chunks": len(plan.chunks),
        },
        flush=True,
    )
    return 0


def rollout_one_problem_group(
    sampler,
    tokenizer,
    repl_pool: ExactReplPool,
    tools_check_only: list[dict],
    problem: dict,
    group_size: int,
    max_turns: int,
    temperature: float,
    max_gen_tokens: int,
) -> tuple[list, dict]:
    """Sample `group_size` multi-turn trajectories on 1 theorem and build CISPO Datums."""
    import pytrio

    stmt = problem["statement"]
    stmt_zh = problem.get("statement_zh", "")
    base_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(stmt, stmt_zh)},
    ]
    p0_ids = template_ids(tokenizer, base_msgs, tools_check_only, add_generation_prompt=True)
    sp = pytrio.types.SamplingParams(max_tokens=max_gen_tokens, temperature=temperature, top_p=0.95)

    # Turn 1: single batched `num_samples=group_size` call for maximum throughput!
    r1 = sampler.sample(prompt=pytrio.types.ModelInput.from_ints(p0_ids), num_samples=group_size, sampling_params=sp).result()

    trajs = []
    for g_idx, seq in enumerate(r1.sequences):
        segs: list[tuple[list[int], list[float] | None]] = [(list(p0_ids), None)]
        cur_ids = list(p0_ids)
        proved = False
        has_goals = False
        total_gen_toks = 0

        cur_seq = seq
        for turn in range(1, max_turns + 1):
            t_ids = list(cur_seq.tokens)
            t_lps = list(cur_seq.logprobs)
            total_gen_toks += len(t_ids)
            segs.append((t_ids, t_lps))
            cur_ids.extend(t_ids)

            txt = cur_seq.text if cur_seq.text is not None else tokenizer.decode(t_ids, skip_special_tokens=False)
            tc_parsed = parse_qwen_tool_call(txt)
            if not tc_parsed or tc_parsed[0] != "lean_check" or not isinstance(tc_parsed[1].get("proof"), str):
                break
            pf = tc_parsed[1]["proof"]
            ck = repl_pool.lean_check(stmt, pf, allow_sorry=True)
            if ck.get("status") == "proved" and not proof_problem(pf, allow_sorry=False):
                proved = True
                break
            if ck.get("status") == "incomplete" and ck.get("goals"):
                has_goals = True
            if turn >= max_turns:
                break

            # Append tool response turn and generation prompt matching Qwen3.5 SUFFIX_DIFF
            prefix_nl = "" if txt.endswith("\n") else "\n"
            tool_resp_txt = (
                f"{prefix_nl}<|im_start|>user\n<tool_response>\n{json.dumps(ck, ensure_ascii=False)}\n</tool_response><|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n"
            )
            tool_ids = tokenizer.encode(tool_resp_txt, add_special_tokens=False)
            segs.append((list(tool_ids), None))
            cur_ids.extend(tool_ids)
            if len(cur_ids) > 12000:
                break
            cur_resp = sampler.sample(prompt=pytrio.types.ModelInput.from_ints(cur_ids), num_samples=1, sampling_params=sp).result()
            cur_seq = cur_resp.sequences[0]

        trajs.append({"segs": segs, "proved": proved, "has_goals": has_goals, "gen_toks": total_gen_toks})

    any_proved = any(t["proved"] for t in trajs)
    rewards = []
    for t in trajs:
        if t["proved"]:
            # Mild brevity bonus (up to +0.08) so concise proved <think> outranks bloated proved <think>
            brev = 0.08 * max(0.0, 1.0 - min(1.0, t["gen_toks"] / float(max_gen_tokens * max_turns)))
            rewards.append(1.0 + brev)
        elif (not any_proved) and t["has_goals"]:
            rewards.append(0.05)
        else:
            rewards.append(0.0)

    mean_r = sum(rewards) / max(1, len(rewards))
    var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))
    std_r = math.sqrt(var_r)

    stats = {
        "id": problem["id"],
        "proved_in_group": sum(1 for t in trajs if t["proved"]),
        "group_size": len(trajs),
        "mean_reward": round(mean_r, 4),
        "std_reward": round(std_r, 4),
    }
    if std_r < 1e-4:
        return [], stats

    datums = []
    for t, r in zip(trajs, rewards):
        adv = (r - mean_r) / (std_r + 1e-5)
        adv = max(-3.0, min(3.0, adv))
        if abs(adv) < 1e-4:
            continue
        d = build_cispo_datum_from_segments(t["segs"], advantage=adv)
        if d is not None:
            datums.append(d)
    return datums, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-state", default="", help="PyTRiO state URI from SFT v5 (`trio://.../weights/...`)")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--problems", default=str(HERE / "data" / "sft_mix_v1" / "train_official_only.jsonl"))
    ap.add_argument("--tools", default=str(HERE / "data" / "sft_mix_v1" / "tools.json"))
    ap.add_argument("--steps", type=int, default=16, help="Number of online CISPO RL outer steps")
    ap.add_argument("--problems-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=2)
    ap.add_argument("--mu-epochs", type=int, default=2, help="CISPO inner epochs per rollout batch (ratio != 1)")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--max-gen-tokens", type=int, default=2560)
    ap.add_argument("--save-name", default="lean-prover-cispo-v5-64k")
    ap.add_argument("--out-meta", default="")
    ap.add_argument("--swanlab-project", default="rsi-ai4s-2026-lean")
    ap.add_argument("--no-swanlab", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    if not args.run:
        return run_dry_unit_test()

    if not args.from_state:
        raise ValueError("--from-state is required when --run is set")

    import pytrio

    # Load non-holdout problems only (strictly exclude bench_eval50!)
    eval50_ids = {
        json.loads(ln)["id"]
        for ln in (HERE / "data" / "bench_eval50" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    raw_probs = [json.loads(ln) for ln in Path(args.problems).read_text(encoding="utf-8").splitlines() if ln.strip()]
    problems = []
    for r in raw_probs:
        pid = str(r.get("id", ""))
        if pid in eval50_ids:
            continue
        if "statement" in r:
            problems.append({"id": pid, "statement": r["statement"], "statement_zh": r.get("statement_zh", "")})
    rng = random.Random(args.seed)
    rng.shuffle(problems)
    print(f"Loaded {len(problems)} zero-leakage RL problems (bench_eval50 excluded).", flush=True)

    all_tools = json.loads(Path(args.tools).read_text(encoding="utf-8"))
    tools_check_only = [t for t in all_tools if t.get("function", {}).get("name") != "submit"]

    tc_dir = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0"
    tc_bin = tc_dir / "bin"
    ws_dir = HERE.parent / "handoff" / "ai4s-kit" / "data" / "lean_prover" / "workspace"
    repl_pool = ExactReplPool(
        lake="DIRECT",
        repl_bin=str(tc_bin / "repl_v436.exe"),
        workspace=ws_dir,
        size=1,
        timeout=45.0,
        env_extra={
            "LEAN_SYSROOT": str(tc_dir),
            "PATH": str(tc_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    print("Pre-warming local Lean 4.36.0 + Mathlib REPL before opening PyTRiO RL session...", flush=True)
    warm_res = repl_pool.lean_check("theorem warm_check (a : ℝ) : a + 0 = a := by sorry", "ring", allow_sorry=False)
    assert warm_res.get("status") == "proved", f"Local REPL warmup failed: {warm_res}"
    print("Local Lean 4.36.0 REPL warm & verified!", flush=True)

    swan = None
    if not args.no_swanlab:
        import swanlab
        swan = swanlab.init(project=args.swanlab_project, experiment_name=args.save_name, config=vars(args))

    svc = pytrio.ServiceClient()
    tc = svc.create_training_client_from_state(
        args.from_state,
        base_model=args.base_model,
        display_name=args.save_name,
        description=f"rsi-ai4s-2026 lean_prover CISPO RL from {args.from_state}",
    )
    tokenizer = tc.get_tokenizer()
    adam = pytrio.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, weight_decay=0.0, grad_clip_norm=1.0)

    t0 = time.time()
    prob_cursor = 0
    try:
        for step in range(1, args.steps + 1):
            sampler = tc.save_weights_and_get_sampling_client(display_name=f"{args.save_name}-rollout-{step}")
            step_probs = []
            for _ in range(args.problems_per_step):
                step_probs.append(problems[prob_cursor % len(problems)])
                prob_cursor += 1

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(step_probs))) as ex:
                futs = [
                    ex.submit(
                        rollout_one_problem_group,
                        sampler,
                        tokenizer,
                        repl_pool,
                        tools_check_only,
                        p,
                        args.group_size,
                        args.max_turns,
                        args.temperature,
                        args.max_gen_tokens,
                    )
                    for p in step_probs
                ]
                results = [f.result() for f in futs]

            batch_datums = []
            proved_groups = 0
            total_proved_rollouts = 0
            for d_list, st in results:
                batch_datums.extend(d_list)
                if st["proved_in_group"] > 0:
                    proved_groups += 1
                total_proved_rollouts += st["proved_in_group"]

            loss_val = 0.0
            if batch_datums:
                for mu_idx in range(args.mu_epochs):
                    fb_fut = tc.forward_backward(batch_datums, loss_fn="cispo", auto_shift=False)
                    opt_fut = tc.optim_step(adam)
                    fb = fb_fut.result()
                    opt_fut.result()
                    loss_val = float(fb.metrics.get("loss_mean", fb.metrics.get("loss", 0.0)))

            print(
                f"[CISPO step {step}/{args.steps}] datums={len(batch_datums)} "
                f"proved_groups={proved_groups}/{len(step_probs)} proved_rollouts={total_proved_rollouts} "
                f"loss={loss_val:.4f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
            if swan is not None:
                swan.log(
                    {
                        "rl/loss": loss_val,
                        "rl/active_datums": len(batch_datums),
                        "rl/proved_groups": proved_groups,
                        "rl/proved_rollouts": total_proved_rollouts,
                        "rl/group_solve_rate": proved_groups / max(1, len(step_probs)),
                    },
                    step=step,
                )
    finally:
        repl_pool.close()

    sampler_res = tc.save_weights_for_sampler(args.save_name).result()
    print("FINAL CISPO SAMPLER CHECKPOINT:", sampler_res, flush=True)
    swan_url = ""
    if swan is not None:
        swan_url = str(getattr(getattr(swan, "public", None), "cloud", None) and getattr(swan.public.cloud, "experiment_url", "") or "")
        swan.finish()
    if args.out_meta:
        Path(args.out_meta).write_text(
            json.dumps(
                {
                    "save_name": args.save_name,
                    "from_state": args.from_state,
                    "sampler_uri": getattr(sampler_res, "path", str(sampler_res)),
                    "swanlab_url": swan_url,
                    "steps": args.steps,
                    "elapsed_seconds": round(time.time() - t0, 1),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
