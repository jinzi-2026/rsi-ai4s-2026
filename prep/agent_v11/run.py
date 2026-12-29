"""V11: single independent model trajectory using the three official Lean tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from openai import APIConnectionError, APITimeoutError, APIStatusError, BadRequestError, OpenAI

from rsijudge import Env


def _install_windows_compat_if_needed() -> None:
    """Windows 本地运行兼容补丁（Linux 审计环境上为完全空操作）。

    rsijudge.topics.lean_prover 在 Windows 上直接调用 POSIX 专有的 os.killpg / signal.SIGKILL，
    且 find_lake / find_repl 不带 .exe 后缀。此函数仅在 sys.platform == 'win32' 时补齐进程树清理与路径发现。
    """
    if sys.platform != "win32":
        return
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = 9  # type: ignore[attr-defined]
    import rsijudge.topics.lean_prover.lean as _rs_lean
    import rsijudge.topics.lean_prover.repl as _rs_repl

    def _win_kill_group(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    _rs_lean.kill_group = _win_kill_group
    _rs_repl.kill_group = _win_kill_group
    _rs_lean._ENV_KEEP = tuple(set(_rs_lean._ENV_KEEP) | {"USERPROFILE", "TEMP", "TMP", "PATHEXT", "COMSPEC"})

    os.environ.setdefault("HOME", str(Path.home()))
    elan_home = Path(os.environ.setdefault("ELAN_HOME", str(Path.home() / ".elan")))
    tc_bin = elan_home / "toolchains" / "leanprover--lean4---v4.36.0" / "bin"
    if (tc_bin / "lake.exe").is_file():
        os.environ.setdefault("RSIJUDGE_LAKE", str(tc_bin / "lake.exe"))
        if (tc_bin / "lean.exe").is_file():
            os.environ.setdefault("RSIJUDGE_LEAN_BIN", str(tc_bin / "lean.exe"))
        path_val = os.environ.get("PATH", "")
        if str(tc_bin).lower() not in path_val.lower():
            os.environ["PATH"] = str(tc_bin) + os.pathsep + path_val
    if (tc_bin / "repl_v436.exe").is_file():
        os.environ.setdefault("RSIJUDGE_LEAN_REPL", str(tc_bin / "repl_v436.exe"))

    ws_hint = os.environ.get("RSIJUDGE_LEAN_WORKSPACE")
    ws_candidates = [Path(ws_hint)] if ws_hint else [Path.cwd() / "data" / "lean_prover" / "workspace"]
    for ws_dir in ws_candidates:
        if ws_dir.is_dir():
            repls = list((ws_dir / ".lake" / "packages").glob("*/.lake/build/bin/repl.exe"))
            if repls:
                if (tc_bin / "lake.exe").is_file() and not (tc_bin / "repl_v436.exe").is_file():
                    import shutil

                    shutil.copy2(repls[0], tc_bin / "repl_v436.exe")
                    os.environ.setdefault("RSIJUDGE_LEAN_REPL", str(tc_bin / "repl_v436.exe"))
                else:
                    os.environ.setdefault("RSIJUDGE_LEAN_REPL", str(repls[0].resolve()))
                break


PYTRIO_BASE_URL = "https://pytrio.com/api/openai/v1"
HERE = Path(__file__).resolve().parent
SYSTEM_PROMPT = (HERE / "prompts" / "system.md").read_text(encoding="utf-8")

REMINDER = "请根据最近的目标或第一处错误，调用 lean_check 验证修改后的完整策略块。"
TRUNCATED_REMINDER = "输出超长。请缩短分析，先调用 lean_check 验证关键步骤。"
MAX_REMINDERS = 2
MAX_TURNS = 32
BUDGET_REMINDER = "现在只剩 submit，请用它提交最有把握的完整修正版，不留 sorry。"
PROVED_REMINDER = (
    "已验证通过。请立即调用 submit，逐字复制刚才 status 为 proved 的 proof，包括缩进，勿再改动。"
)
FINAL_TURNS = 2
DEFAULT_BUDGET = 12
HARD_BUDGET = 30


def system_prompt(budget: int = DEFAULT_BUDGET) -> str:
    return SYSTEM_PROMPT.strip().replace("{{budget}}", str(budget or HARD_BUDGET))


CONTEXT_WINDOW = 131_072
SMALL_CONTEXT_MODELS = {"Qwen/Qwen3.5-4B": 65_536}
KEEP_RECENT_TOOL_RESULTS = (8, 4, 2, 1)
ELIDED = '{"note": "earlier tool result omitted to save context"}'
ELIDED_ARGS = '{"note": "earlier arguments omitted to save context"}'

_FOLD_LOG_LOCK = threading.Lock()


def budget_exceeded(result) -> bool:
    text = result[0].get("text", "") if isinstance(result, list) and result else result
    try:
        error = json.loads(text).get("error")
    except (TypeError, ValueError, AttributeError):
        return False
    return isinstance(error, dict) and error.get("code") == "BUDGET_EXCEEDED"


def is_proved_result(result) -> bool:
    text = result[0].get("text", "") if isinstance(result, list) and result else result
    try:
        return json.loads(text).get("status") == "proved"
    except (TypeError, ValueError, AttributeError):
        return False


def complete(client: OpenAI, **kwargs) -> SimpleNamespace:
    last_err: Exception | None = None
    for attempt_idx in range(4):
        content, reasoning, calls, finish = [], [], {}, None
        try:
            for chunk in client.chat.completions.create(stream=True, **kwargs):
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    content.append(delta.content)
                extra = getattr(delta, "model_extra", None) or {}
                piece = (
                    getattr(delta, "reasoning_content", None)
                    or extra.get("reasoning_content")
                    or extra.get("reasoning")
                )
                if piece:
                    reasoning.append(piece)
                for tc in delta.tool_calls or []:
                    call = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        call["id"] = tc.id
                    if tc.function and tc.function.name:
                        call["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        call["arguments"] += tc.function.arguments
                if choice.finish_reason:
                    finish = choice.finish_reason
            last_err = None
            break
        except BadRequestError:
            raise
        except (APIConnectionError, APITimeoutError, APIStatusError) as e:
            if isinstance(e, APIStatusError) and e.status_code not in (408, 409, 429, 500, 502, 503, 504):
                raise
            last_err = e
            time.sleep(min(15.0, 2.0 * (2**attempt_idx)))
    if last_err is not None:
        raise last_err
    tool_calls = [
        SimpleNamespace(id=c["id"], function=SimpleNamespace(name=c["name"], arguments=c["arguments"]))
        for _, c in sorted(calls.items())
    ]
    message = SimpleNamespace(
        content="".join(content),
        tool_calls=tool_calls or None,
        reasoning_content="".join(reasoning) or None,
        model_extra={},
    )
    return SimpleNamespace(message=message, finish_reason=finish)


def estimate_tokens(messages: list[dict]) -> int:
    return len(json.dumps(messages, ensure_ascii=False)) // 2


def _sendable_call(call: dict) -> dict:
    try:
        if isinstance(json.loads(call["function"]["arguments"]), dict):
            return call
    except (ValueError, TypeError):
        pass
    return {**call, "function": {**call["function"], "arguments": "{}"}}


def to_request(messages: list[dict], tools: list[dict], limit: int) -> tuple[list[dict], int, bool]:
    request = []
    for m in messages:
        m = dict(m)
        m.pop("reasoning_content", None)
        if m.get("tool_calls"):
            m["tool_calls"] = [_sendable_call(c) for c in m["tool_calls"]]
        request.append(m)
    schema = estimate_tokens(tools)
    folded = any(m.get("tool_calls") != r.get("tool_calls") for m, r in zip(messages, request))
    for keep in KEEP_RECENT_TOOL_RESULTS:
        if estimate_tokens(request) + schema <= limit:
            break
        tool_indexes = [i for i, m in enumerate(request) if m["role"] == "tool"]
        for i in tool_indexes[:-keep]:
            request[i]["content"] = ELIDED
            folded = True
        call_indexes = [i for i, m in enumerate(request) if m.get("tool_calls")]
        for i in call_indexes[:-keep]:
            request[i]["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": ELIDED_ARGS}}
                for c in request[i]["tool_calls"]
            ]
            folded = True
    # One Lean diagnostic can be longer than the entire input window. Preserve
    # the beginning (first error) and the end (local goal), and log the view.
    if estimate_tokens(request) + schema > limit:
        for m in request:
            if m["role"] == "tool" and isinstance(m["content"], str) and len(m["content"]) > 6000:
                m["content"] = m["content"][:4000] + "\n[... truncated ...]\n" + m["content"][-1600:]
                folded = True
    return request, estimate_tokens(request) + schema, folded


def _record_folded_request(
    fold_log_path: Path | None,
    task_id: str,
    attempt: int,
    call_idx: int,
    request: list[dict],
    tools: list[dict],
    max_tokens: int,
) -> None:
    if fold_log_path is None:
        return
    rec = {
        "task_id": task_id,
        "attempt": attempt,
        "model_call": call_idx,
        "request_messages": request,
        "tools": tools,
        "max_tokens": max_tokens,
    }
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _FOLD_LOG_LOCK:
        fold_log_path.parent.mkdir(parents=True, exist_ok=True)
        with fold_log_path.open("a", encoding="utf-8") as f:
            f.write(line)


def ask(
    client: OpenAI,
    args: argparse.Namespace,
    messages: list[dict],
    tools: list[dict],
    extra_body: dict | None,
    *,
    fold_log_path: Path | None = None,
    task_id: str = "",
    attempt: int = 0,
    call_idx: int = 0,
):
    limit = args.context_limit
    for retry in (False, True):
        request, estimated, folded = to_request(messages, tools, limit)
        max_tokens = min(args.max_tokens, args.context_window - estimated * 11 // 10)
        if max_tokens < 1:
            return None, estimated
        try:
            res = complete(
                client,
                model=args.model,
                messages=request,
                tools=tools,
                extra_body=extra_body,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=max_tokens,
            )
            if folded:
                _record_folded_request(fold_log_path, task_id, attempt, call_idx, request, tools, max_tokens)
            return res, estimated
        except BadRequestError:
            if estimated < args.context_window // 2:
                raise
            if retry:
                return None, estimated
            limit = min(limit * 2 // 3, estimated - 1)
    return None, 0


def make_solve(client: OpenAI, args: argparse.Namespace, env: Env):
    no_thinking = (
        {"enable_thinking": False}
        if "pytrio.com" in args.base_url
        else {"chat_template_kwargs": {"enable_thinking": False}}
    )
    extra_body = no_thinking if args.no_thinking else None
    fold_log_path = (env.store.root / "folded_requests.jsonl") if env.store is not None else None

    def solve(task) -> None:
        tools = task.tool_schemas
        check_tools = [x for x in tools if x["function"]["name"] != "submit"]
        submit_only = [x for x in tools if x["function"]["name"] == "submit"]
        offered = check_tools
        budget = args.soft_tool_budget or HARD_BUDGET
        query_count = 0
        previous_queries = set()
        consecutive_queries = 0
        pause_lookups = False
        request_stats = []
        final_reason = None
        proved_proof = None
        final_turns = None
        has_proved = False
        tool_calls_used = 0
        messages = [
            {"role": "system", "content": system_prompt(budget)},
            {
                "role": "user",
                "content": f"题目：{task.input.get('statement_zh') or '（无中文题面）'}\n\n"
                f"Lean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{task.input['statement']}\n```",
            },
        ]
        reminders = 0
        model_calls = 0
        truncated = 0
        overflow = False
        max_input_est = 0

        def save():
            sent = (task.answer or {}).get("proof")
            task.save_messages(
                messages,
                tools=tools,
                stats={
                    "model_calls": model_calls,
                    "reminders": reminders,
                    "truncated_replies": truncated,
                    "context_overflow": overflow,
                    "max_input_tokens": max_input_est,
                    "queries": query_count,
                    "proof_checked": has_proved,
                    "final_reason": final_reason,
                    "submitted_proved_verbatim": bool(sent and sent == proved_proof),
                    "requests": request_stats,
                },
            )

        # The working-turn cap must not cut off the separate submit phase.
        for turn in range(args.max_turns + FINAL_TURNS):
            if final_turns is None and turn == args.max_turns:
                final_reason = "turn_limit"
                final_turns, offered = FINAL_TURNS, submit_only
                messages.append({"role": "user", "content": BUDGET_REMINDER})
            if final_turns is not None:
                if final_turns <= 0:
                    break
                final_turns -= 1
            choice, est = ask(
                client,
                args,
                messages,
                offered,
                extra_body,
                fold_log_path=fold_log_path,
                task_id=task.task_id,
                attempt=task.attempt,
                call_idx=model_calls + 1,
            )
            max_input_est = max(max_input_est, est)
            if choice is None:
                overflow = True
                break
            request_stats.append(
                {
                    "tools": [t["function"]["name"] for t in offered],
                    "estimated_input": est,
                    "finish": choice.finish_reason,
                }
            )
            reply = choice.message
            model_calls += 1
            truncated += choice.finish_reason == "length"

            assistant = {"role": "assistant", "content": reply.content or ""}
            extra = getattr(reply, "model_extra", None) or {}
            reasoning = (
                getattr(reply, "reasoning_content", None)
                or extra.get("reasoning_content")
                or extra.get("reasoning")
            )
            if reasoning:
                assistant["reasoning_content"] = reasoning
            if reply.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for c in reply.tool_calls
                ]
            elif not assistant["content"].strip():
                assistant["content"] = (
                    "(output truncated)" if choice.finish_reason == "length" else "(no output)"
                )
            messages.append(assistant)

            if not reply.tool_calls:
                if final_turns is not None:
                    notice = PROVED_REMINDER if has_proved else BUDGET_REMINDER
                elif reminders < MAX_REMINDERS:
                    notice = TRUNCATED_REMINDER if choice.finish_reason == "length" else REMINDER
                else:
                    final_reason = "no_tool"
                    final_turns, offered = FINAL_TURNS, submit_only
                    notice = BUDGET_REMINDER
                if final_turns != 0:
                    reminders += 1
                    messages.append({"role": "user", "content": notice})
                continue

            exhausted = False
            for call in reply.tool_calls:
                name = call.function.name
                if name == "submit":
                    # Preserve the full assistant turn even if the transport fails.
                    save()
                result = task.call_tool(name, call.function.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "name": name, "content": result})
                if task.submitted or task.failed:
                    save()
                    return
                if name in ("lean_check", "lean_query"):
                    tool_calls_used += 1
                    query_count += name == "lean_query"
                    if name == "lean_query":
                        consecutive_queries += 1
                        try:
                            code = json.loads(call.function.arguments)["code"]
                            query = code.strip() if isinstance(code, str) else ""
                        except (KeyError, ValueError, TypeError):
                            query = ""
                        pause_lookups = not query or query in previous_queries or consecutive_queries >= 3
                        previous_queries.add(query)
                    else:
                        consecutive_queries = 0
                        pause_lookups = False
                if name == "lean_check" and is_proved_result(result):
                    has_proved = True
                    proved_proof = json.loads(call.function.arguments)["proof"]
                exhausted = exhausted or budget_exceeded(result)
            if has_proved or exhausted or tool_calls_used >= budget or final_turns is not None:
                if final_turns is None:
                    final_turns = FINAL_TURNS
                    final_reason = "proved" if has_proved else "budget"
                offered = submit_only
                if final_turns:
                    messages.append(
                        {"role": "user", "content": PROVED_REMINDER if has_proved else BUDGET_REMINDER}
                    )
            else:
                # Distinct signature lookups can be useful. Pause only after a
                # repeat, a malformed query, a series of three, or on the last check.
                remaining = budget - tool_calls_used
                if pause_lookups or remaining == 1:
                    offered = [t for t in check_tools if t["function"]["name"] == "lean_check"]
                else:
                    offered = check_tools
                if remaining in (1, 3):
                    messages.append(
                        {
                            "role": "user",
                            "content": f"还可检查 {remaining} 次。请尽快补全缺口，优先检查完整证明。",
                        }
                    )
        save()

    return solve


def main() -> None:
    parser = argparse.ArgumentParser(description="形式化定理证明赛道 Agent v11")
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
                "version": "v11",
                "max_turns": args.max_turns,
                "context_window": args.context_window,
                "context_limit": args.context_limit,
            },
        }
        env = Env("lean_prover", mode="test", meta=meta, **common)

    try:
        if args.mode == "test" and env.store:
            fingerprint = hashlib.sha256(Path(__file__).read_bytes() + SYSTEM_PROMPT.encode()).hexdigest()
            config = {**meta, "code_and_prompt_sha256": fingerprint}
            config_path = env.store.root / "inference.json"
            if config_path.exists():
                if json.loads(config_path.read_text(encoding="utf-8")) != config:
                    raise RuntimeError("续跑的推理配置或代码已变化，已停止。请恢复原版。")
            else:
                if env.store.trajectories_path.exists() or env.store.unconfirmed_path.exists():
                    raise RuntimeError("已有轨迹但缺少 V11 推理配置，禁止混用版本。")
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
