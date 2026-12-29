"""Single-trajectory V12. The model owns every proof, tool call and submission."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock
from dataclasses import dataclass, field

from openai import BadRequestError, OpenAI
from rsijudge import Env

HERE = Path(__file__).resolve().parent
# In the submission archive the frozen V11 transport lives next to this file.
if not __package__ and not (HERE / "agent_v11" / "run.py").is_file():
    sys.path.insert(0, str(HERE.parent))
from agent_v11 import run as base

PYTRIO_BASE_URL = base.PYTRIO_BASE_URL
DEFAULT_BUDGET, HARD_BUDGET = base.DEFAULT_BUDGET, base.HARD_BUDGET
MAX_TURNS, FINAL_TURNS = base.MAX_TURNS, base.FINAL_TURNS
CONTEXT_WINDOW, SMALL_CONTEXT_MODELS = base.CONTEXT_WINDOW, base.SMALL_CONTEXT_MODELS
_install_windows_compat_if_needed = base._install_windows_compat_if_needed
SYSTEM_PROMPT = (HERE / "prompts/system.md").read_text(encoding="utf8")
PROVED_REMINDER = base.PROVED_REMINDER
BUDGET_REMINDER = base.BUDGET_REMINDER
LOG_LOCK = Lock()
REVISION = "12.1"
THINKING_POLICY = "brief_on_missing_proved_or_final_retry"


def system_prompt(budget=DEFAULT_BUDGET):
    return SYSTEM_PROMPT.strip().replace("{{budget}}", str(budget or HARD_BUDGET))


def opening(statement, statement_zh, budget=DEFAULT_BUDGET):
    return [
        {"role": "system", "content": system_prompt(budget)},
        {"role": "user", "content": f"题目：{statement_zh or '（无中文题面）'}\n\n"
         f"Lean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{statement}\n```"},
    ]


def fingerprint():
    parts = (Path(__file__).read_bytes(), SYSTEM_PROMPT.encode(),
             Path(base.__file__).read_bytes(), base.SYSTEM_PROMPT.encode())
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def as_object(value):
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, dict) and "text" in value and value.get("type") == "text":
        value = value["text"]
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def short(text, width=160):
    value = " ".join(str(text).split())
    return value if len(value) <= width else value[:width - 1] + "…"


def reason(output, proof):
    """Return a category, a small diagnostic and a targeted next-step instruction."""
    if output.get("error"):
        code = output["error"].get("code")
        if code == "INVALID_ARGUMENT":
            return "invalid", "参数有误或未闭合", "只发送一个含 proof 字符串的完整工具调用。缩短策略块，检查转义。"
        return "sdk", short(code), "根据工具错误简化策略，遵守输入限制，换一种做法。"
    if output.get("status") == "incomplete":
        goals = output.get("goals") or []
        focus = short(goals[0].get("goal", ""), 300) if goals else ""
        return "goal", f"还有 {len(goals)} 个缺口。{focus}", "保留可编译的结构，先填最前面的缺口。"
    errors = [m for m in output.get("messages", []) if m.get("severity") == "error"]
    if not errors:
        return "unknown", "未证完", "重新核对目标与策略块。"
    err = min(errors, key=lambda m: m.get("line") or 10**9)
    line = err.get("line") or 0
    lines = proof.splitlines()
    focus = f"第 {line} 行 {short(lines[line-1], 88)}" if 0 < line <= len(lines) else ""
    text = err.get("text", "")
    info = f"{focus} {short(text, 205)}"
    if "⊢" in text and "⊢" not in info:
        info += " 目标 ⊢ " + short(text.rsplit("⊢", 1)[1], 120)
    rules = (
        ("done", "no goals to be solved", "前面的策略已关闭目标。删除多余步骤，检查缩进和分支。"),
        ("name", "unknown (identifier|constant|tactic|namespace)|invalid field",
         "勿再猜同名引理。必要时用 lean_query 核验签名，或改用基础策略。"),
        ("parse", "unexpected|expected token|invalid syntax|unterminated",
         "检查缩进、括号、绑定符和分支。去掉围栏、定理头及最外层 by。"),
        ("type", "type mismatch|failed to synthesize|function expected|application type|has type",
         "比较实际与期望类型，先处理类型转换、隐式参数或实例，再使用引理。"),
        ("limit", "heartbeats|timeout|recursion depth",
         "拆开过大的化简或数值计算，给出中间等式，不要扩大穷举。"),
        ("arith", "linarith|omega|ring tactic|positivity|norm_num",
         "当前算术策略缺前提。请证明缺少的界、符号、非零性或代数等式，再使用它。"),
        ("stuck", "unsolved goals|no progress|tactic .*failed",
         "针对剩余目标补一个关键步骤，先核对假设和目标方向。"),
    )
    for kind, pattern, hint in rules:
        if re.search(pattern, text, re.I):
            return kind, info, hint
    return "other", info, "修复首错后再处理后续错误。"


@dataclass
class Progress:
    """State is per SDK attempt. It is never indexed by problem or shared across attempts."""
    proofs: set = field(default_factory=set)
    queries: set = field(default_factory=set)
    history: list = field(default_factory=list)
    checks: int = 0
    lookups: int = 0
    repeated: int = 0
    repeated_queries: int = 0
    pivots: int = 0
    invalid: int = 0
    proved: str | None = None
    pause_query: bool = False
    compact: bool = False
    brief: bool = False
    visible_since: int = 2
    last_problem: str = ""
    last_hint: str = ""

    @property
    def used(self):
        return self.checks + self.lookups

    def observe(self, name, raw, result):
        args, out = as_object(raw), as_object(result)
        self.compact = self.brief = False
        if name == "lean_query":
            self.lookups += 1
            code = args.get("code")
            query = code.strip() if isinstance(code, str) else ""
            self.pause_query = True
            if not query or query in self.queries or out.get("error"):
                self.repeated_queries += int(bool(query) and query in self.queries)
                self.last_hint = "查询未取得新进展。不要重复查询，换用已知事实检查完整证明。"
            else:
                self.last_hint = "按查询实际返回的名称和类型修复刚才的证明，调用 lean_check。"
            self.queries.add(query)
            return
        if name != "lean_check":
            self.last_hint = "使用当前提供的工具，每轮只调用一个。"
            return
        self.checks += 1
        proof = args.get("proof")
        proof = proof if isinstance(proof, str) else ""
        if out.get("status") == "proved" and proof.strip():
            self.proved = proof
            return
        kind, issue, advice = reason(out, proof)
        self.invalid += int(kind == "invalid")
        # Do not normalize away indentation. Lean tactics are layout sensitive.
        token = proof.replace("\r\n", "\n").rstrip()
        duplicate = bool(token) and token in self.proofs
        if token:
            self.proofs.add(token)
        self.repeated += int(duplicate)
        again = bool(self.last_problem) and issue == self.last_problem
        self.last_problem = issue
        self.history.append((kind, issue))
        self.pause_query = kind == "invalid" or (kind != "name" and duplicate)
        self.compact = duplicate or kind == "invalid" or again
        if duplicate or again:
            self.pivots += 1
            marker = "同一份证明已经检查失败" if duplicate else "首错仍然没有变化"
            step = ("改用短证明，直接利用假设与目标类型，避开刚才的失败路线。"
                    if self.pivots % 2 else
                    "找出缺少的一个中间结论，先用 have 证明它，再推导目标。")
            advice = f"{marker}。{step} {advice}"
        self.last_hint = f"{issue}\n{advice}"

    def guidance(self, remaining):
        # Carry a compact record of failed steps even after dropping old tool outputs.
        seen = []
        for _, info in reversed(self.history):
            item = short(info, 85)
            if info != self.last_problem and item not in seen:
                seen.append(item)
            if len(seen) == 2:
                break
        memory = "此前未通过的步骤：" + " / ".join(seen) + "\n" if seen else ""
        close = "请检查完整证明，不再查库或留缺口。" if remaining <= 2 else "请调用一个工具继续。"
        return f"{memory}{self.last_hint}\n还可检查 {remaining} 次。{close}"

    def final_hint(self):
        if self.proved:
            return PROVED_REMINDER
        return ((self.last_hint + "\n") if self.last_hint else "") + BUDGET_REMINDER


def context(messages, state, final):
    """Keep original task and coherent tool turns. Never cut a call from its result."""
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not starts:
        return list(messages)
    if state.proved:
        for i in reversed(starts):
            if any(c["function"]["name"] == "lean_check" and
                   as_object(c["function"]["arguments"]).get("proof") == state.proved
                   for c in messages[i].get("tool_calls", [])):
                return messages[:2] + messages[i:]
    if state.compact and messages[-1]["role"] == "user":
        # The pivot survives subsequent turns, including the budget transition.
        # Never feed a dropped malformed block back into the next repair prompt.
        state.visible_since = len(messages)
        return [messages[0], {**messages[1], "content": messages[1]["content"] + "\n\n" + messages[-1]["content"]}]
    starts = [i for i in starts if i >= state.visible_since]
    keep = 2 if final else 3
    return messages[:2] + messages[starts[max(0, len(starts) - keep)]:] if starts else messages[:2]


def record_request(path, task_id, attempt, turn, request, tools, cap, options):
    entry = {"task_id": task_id, "attempt": attempt, "model_call": turn,
             "request_messages": request, "tools": tools, "max_tokens": cap,
             "extra_body": options}
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    if path is not None:
        with LOG_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf8", newline="\n") as f:
                f.write(line)
    return hashlib.sha256(line.encode()).hexdigest()


def transport_view(messages):
    # Removing private reasoning for the chat template can leave a completely
    # empty assistant turn. PyTRiO rejects it if a later view includes this turn
    # again. Annotate the input copy only, never the recorded assistant message.
    return [
        {**m, "content": "(no visible output)"}
        if m["role"] == "assistant" and not m.get("tool_calls") and not (m.get("content") or "").strip()
        else m
        for m in messages
    ]


def ask(client, args, messages, tools, extra_body, *, fold_log_path, task_id, attempt, call_idx):
    limit = args.context_limit
    messages = transport_view(messages)
    for retry in (False, True):
        request, estimated, _ = base.to_request(messages, tools, limit)
        cap = min(args.max_tokens, args.context_window - estimated * 11 // 10)
        if cap < 1 or estimated > limit:
            return None, estimated
        try:
            response = base.complete(client, model=args.model, messages=request, tools=tools,
                                     extra_body=extra_body, temperature=args.temperature,
                                     top_p=args.top_p, max_tokens=cap)
        except BadRequestError as e:
            if retry or not re.search(r"context.length|maximum context|too many tokens|input too long", str(e), re.I):
                raise
            limit = min(limit * 2 // 3, estimated - 1)
            continue
        # Context selection changes even when it fits. Save *every* actual model input.
        response.request_digest = record_request(fold_log_path, task_id, attempt, call_idx,
                                                 request, tools, cap, extra_body)
        return response, estimated
    return None, 0


def assistant_message(reply):
    msg = {"role": "assistant", "content": reply.content or ""}
    extra = getattr(reply, "model_extra", None) or {}
    reasoning = getattr(reply, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning")
    if reasoning:
        msg["reasoning_content"] = reasoning
    if reply.tool_calls:
        msg["tool_calls"] = [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in reply.tool_calls
        ]
    return msg


def make_solve(client, args, env):
    no_thinking = ({"enable_thinking": False} if "pytrio.com" in args.base_url
                   else {"chat_template_kwargs": {"enable_thinking": False}})
    log_path = env.store.root / "folded_requests.jsonl" if env.store is not None else None
    budget = args.soft_tool_budget or HARD_BUDGET

    def solve(task):
        state = Progress()
        tools = task.tool_schemas
        messages = opening(task.input["statement"], task.input.get("statement_zh"), budget)
        requests = []
        final_reason = None
        submit_turns = 0
        misses = 0
        overflow = False

        def save():
            sent = (task.answer or {}).get("proof")
            task.save_messages(messages, tools=tools, stats={
                "revision": REVISION, "model_id": args.model,
                "model_calls": len(requests), "requests": requests,
                "max_input_tokens": max((r["estimated_input"] for r in requests), default=0),
                "truncated_replies": sum(r["finish"] == "length" for r in requests),
                "context_overflow": overflow, "queries": state.lookups,
                "distinct_proofs": len(state.proofs), "repeat_checks": state.repeated,
                "repeat_queries": state.repeated_queries, "pivots": state.pivots,
                "invalid_checks": state.invalid, "proof_checked": bool(state.proved),
                "final_reason": final_reason,
                "submitted_proved_verbatim": bool(sent and sent == state.proved),
            })

        for turn in range(args.max_turns + FINAL_TURNS):
            if final_reason is None and turn >= args.max_turns:
                final_reason = "turn_limit"
                messages.append({"role": "user", "content": state.final_hint()})
            if final_reason:
                if submit_turns >= FINAL_TURNS:
                    break
                submit_turns += 1
                names = {"submit"}
            elif state.pause_query or budget - state.used <= 2:
                names = {"lean_check"}
            else:
                names = {"lean_check", "lean_query"}
            offered = [t for t in tools if t["function"]["name"] in names]
            view = context(messages, state, bool(final_reason))
            brief = args.no_thinking or state.brief or bool(state.proved) or submit_turns >= 2
            choice, est = ask(client, args, view, offered, no_thinking if brief else None,
                              fold_log_path=log_path, task_id=task.task_id, attempt=task.attempt,
                              call_idx=len(requests) + 1)
            if choice is None:
                overflow = True
                break
            reply = choice.message
            requests.append({"tools": [t["function"]["name"] for t in offered],
                             "estimated_input": est, "finish": choice.finish_reason,
                             "thinking": not brief, "input_sha256": choice.request_digest})
            messages.append(assistant_message(reply))
            if not reply.tool_calls:
                misses += 1
                state.compact = state.brief = True
                if not final_reason and misses > base.MAX_REMINDERS:
                    final_reason = "no_tool"
                hint = (state.final_hint() if final_reason else
                        "上轮输出过长或没有调用工具。缩短分析，只调用一次 lean_check 并给出简洁的完整策略块。")
                if not final_reason and state.last_hint:
                    hint += "\n" + state.last_hint
                if submit_turns < FINAL_TURNS:
                    messages.append({"role": "user", "content": hint})
                continue

            misses = 0
            for call in reply.tool_calls:
                name, raw = call.function.name, call.function.arguments
                if name == "submit":
                    save()
                result = task.call_tool(name, raw)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                if task.submitted or task.failed:
                    save()
                    return
                state.observe(name, raw, result)
                if state.proved:
                    final_reason = "proved"
                elif not final_reason and (state.used >= budget or base.budget_exceeded(result)):
                    final_reason = "budget"
            if submit_turns < FINAL_TURNS:
                hint = state.final_hint() if final_reason else state.guidance(budget - state.used)
                messages.append({"role": "user", "content": hint})
        save()

    return solve


def main() -> None:
    parser = argparse.ArgumentParser(description="形式化定理证明赛道 Agent v12")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--base-url", default=PYTRIO_BASE_URL)
    parser.add_argument("--api-key", default=os.environ.get("PYTRIO_API_KEY"))
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B:peft:256k")
    parser.add_argument("--model-id", help="正式评测声明的 model_id，默认同 --model")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument(
        "--soft-tool-budget",
        type=int,
        default=DEFAULT_BUDGET,
        help="未证完时最多调用多少次 lean_check/lean_query 后转入收尾提交（0 表示用满 30 次）",
    )
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--context-window", type=int)
    parser.add_argument("--context-limit", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    if args.context_window is None:
        args.context_window = SMALL_CONTEXT_MODELS.get(args.model, CONTEXT_WINDOW)
    if args.context_limit is None:
        args.context_limit = (args.context_window - min(args.max_tokens, 16384)) * 9 // 10

    if not (
        0 <= args.soft_tool_budget <= HARD_BUDGET
        and args.max_turns > 0
        and 0 < args.max_tokens < args.context_window <= CONTEXT_WINDOW
        and 0 < args.context_limit <= args.context_window
    ):
        parser.error("检查工具预算、最大轮数和上下文参数，赛道上限 30 次、128K。")
    if args.workers < 1 or args.attempts < 1:
        parser.error("workers and attempts must be positive")
    if not args.api_key:
        parser.error("请设置 PYTRIO_API_KEY，不会读取其他服务的密钥。")
    if args.mode == "test":
        if not args.model.startswith("trio://") or "/sampler_weights/" not in args.model:
            parser.error("正式评测请指定实际后训练的 PyTRiO sampler 权重。")
        if args.model_id and args.model_id != args.model:
            parser.error("正式评测 model_id 必须与实际 model 一致。")
        if args.base_url.rstrip("/") != PYTRIO_BASE_URL:
            parser.error("正式评测仅向 PyTRiO 发送请求。")
    if args.data_dir:
        os.environ.setdefault("RSIJUDGE_LEAN_WORKSPACE", str(Path(args.data_dir).resolve() / "workspace"))
    _install_windows_compat_if_needed()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600, max_retries=0)
    common = {"output_dir": args.output_dir}
    if args.data_dir:
        common["data_dir"] = args.data_dir
    if args.mode == "train":
        env = Env("lean_prover", mode="train", attempts=args.attempts, record=True, **common)
    else:
        # Check local dependencies before using a round slot.
        probe = Env("lean_prover", mode="train", **common)
        try:
            workspace = probe.topic.workspace
            toolchain = workspace / "lean-toolchain"
            if not toolchain.is_file() or toolchain.read_text().strip() != "leanprover/lean4:v4.36.0":
                parser.error("请先配置官方 Lean 4.36.0 工作区。")
            probe.topic.pool()
        finally:
            probe.topic.close()
        meta = {
            "model_id": args.model_id or args.model,
            "sampling": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "thinking": not args.no_thinking,
            },
            "agent": {
                "soft_tool_budget": args.soft_tool_budget,
                "version": "v12",
                "revision": REVISION,
                "thinking_policy": "off" if args.no_thinking else THINKING_POLICY,
                "max_turns": args.max_turns,
                "context_window": args.context_window,
                "context_limit": args.context_limit,
            },
        }
        env = Env("lean_prover", mode="test", meta=meta, **common)

    try:
        if args.mode == "test" and env.store:
            code_hash = fingerprint()
            config = {**meta, "code_and_prompt_sha256": code_hash}
            config_path = env.store.root / "inference.json"
            if config_path.exists():
                if json.loads(config_path.read_text(encoding="utf-8")) != config:
                    raise RuntimeError("续跑的推理配置或代码已变化，已停止。请恢复原版。")
            else:
                if env.store.trajectories_path.exists() or env.store.unconfirmed_path.exists():
                    raise RuntimeError("已有轨迹但缺少 V12 推理配置，禁止混用版本。")
                current = env.status()
                declared = current.get("meta") or {}
                conflict = any(declared[k] != v for k, v in meta.items() if k in declared)
                if conflict or (current.get("progress") or {}).get("submitted", 0):
                    raise RuntimeError("轮次已在其他目录运行或配置不匹配，请在原目录续跑。")
                config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        summary = env.run(make_solve(client, args, env), workers=args.workers)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary.get("failed"):
            raise SystemExit(2)
    finally:
        env.topic.close()


if __name__ == "__main__":
    main()
