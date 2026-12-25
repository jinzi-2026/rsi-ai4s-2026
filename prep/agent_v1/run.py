"""形式化定理证明赛道 Agent v1（基于官方最新版 run.py 增强审计合规日志与静态避坑提示）。

增强点（100% 遵守 topics/lean_prover.md 与 sdk.md）：
  1. 完整继承官方最新版流式请求、BUDGET_EXCEEDED 自动收尾（仅保留 submit 最多 2 轮）、上下文压缩；
  2. 严格落实 sdk.md 第 370-371 行要求：当发生上下文折叠（ELIDED）使模型实际输入与原始 messages
     不一致时，线程安全地将实际发送的 request 追加记录到同轮次目录下的 `folded_requests.jsonl`，
     随补充材料一并打包备查；
  3. 仅使用单个 Qwen3.5-4B 后训练模型、单条自主轨迹、零证明库、零外部模型。
"""

from __future__ import annotations

import argparse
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

REMINDER = "你还没有提交证明。请继续用 lean_check 检查并修改（不确定引理名可先调用 lean_query），确认 status 为 proved 后调用 submit。"
TRUNCATED_REMINDER = "上一轮思考超出了输出长度上限，没有任何输出。请少想一些，复杂证明先用 `have h1 : ... := by sorry` 调 lean_check 搭骨架（或用 lean_query 查引理），确认 proved 后调用 submit。"
MAX_REMINDERS = 2
MAX_TURNS = 20
BUDGET_REMINDER = "工具调用次数已经用完，现在只能调用 submit。请提交你目前最好的不含 sorry 的完整证明。"
SOFT_BUDGET_REMINDER = "检查轮次已达上限，现在只能调用 submit。请提交你目前最好的不含 sorry 的完整证明。"
PROVED_REMINDER = "lean_check 已确认 status 为 proved，现在请立即调用 submit 原样提交刚才通过核验的证明。"
FINAL_TURNS = 2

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
                piece = getattr(delta, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning")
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
            time.sleep(min(15.0, 2.0 * (2 ** attempt_idx)))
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
        json.loads(call["function"].get("arguments") or "{}")
        return call
    except ValueError:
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
    folded = False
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
    return request, estimate_tokens(request) + schema, folded


def _record_folded_request(fold_log_path: Path | None, task_id: str, attempt: int, call_idx: int, request: list[dict]) -> None:
    if fold_log_path is None:
        return
    rec = {"task_id": task_id, "attempt": attempt, "model_call": call_idx, "request_messages": request}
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
        max_tokens = max(1024, min(args.max_tokens, args.context_window - estimated * 11 // 10))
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
                _record_folded_request(fold_log_path, task_id, attempt, call_idx, request)
            return res, estimated
        except BadRequestError:
            if retry:
                return None, estimated
            if estimated < args.context_window // 2:
                raise
            limit = limit * 2 // 3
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
        offered = check_tools if not args.allow_unverified_submit else tools
        final_turns = None
        has_proved = False
        tool_calls_used = 0
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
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
        for _ in range(args.max_turns):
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
            reply = choice.message
            model_calls += 1
            truncated += choice.finish_reason == "length"

            assistant = {"role": "assistant", "content": reply.content or ""}
            extra = getattr(reply, "model_extra", None) or {}
            reasoning = getattr(reply, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning")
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
                assistant["content"] = "(output truncated)" if choice.finish_reason == "length" else "(no output)"
            messages.append(assistant)

            if not reply.tool_calls:
                if reminders >= MAX_REMINDERS:
                    break
                reminders += 1
                messages.append(
                    {
                        "role": "user",
                        "content": BUDGET_REMINDER
                        if final_turns is not None
                        else TRUNCATED_REMINDER
                        if choice.finish_reason == "length"
                        else REMINDER,
                    }
                )
                continue
            exhausted = False
            for call in reply.tool_calls:
                result = task.call_tool(call.function.name, call.function.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.function.name, "content": result})
                if call.function.name in ("lean_check", "lean_query"):
                    tool_calls_used += 1
                if call.function.name == "lean_check" and is_proved_result(result):
                    has_proved = True
                exhausted = exhausted or budget_exceeded(result)
            if task.submitted:
                break
            if has_proved:
                if final_turns is None:
                    offered = submit_only
                    final_turns = FINAL_TURNS
                else:
                    messages.append({"role": "user", "content": PROVED_REMINDER})
            elif exhausted and final_turns is None:
                offered = submit_only
                final_turns = 1
                messages.append({"role": "user", "content": BUDGET_REMINDER})
            elif args.soft_tool_budget > 0 and tool_calls_used >= args.soft_tool_budget and final_turns is None:
                offered = submit_only
                final_turns = 1
                messages.append({"role": "user", "content": SOFT_BUDGET_REMINDER})

        task.save_messages(
            messages,
            tools=tools,
            stats={
                "model_calls": model_calls,
                "reminders": reminders,
                "truncated_replies": truncated,
                "context_overflow": overflow,
                "max_input_tokens": max_input_est,
            },
        )

    return solve


def main() -> None:
    parser = argparse.ArgumentParser(description="形式化定理证明赛道 Agent v1")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--base-url", default=PYTRIO_BASE_URL)
    parser.add_argument("--api-key", default=os.environ.get("PYTRIO_API_KEY") or os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B:peft:256k")
    parser.add_argument("--model-id", help="正式评测声明的 model_id，默认同 --model")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--soft-tool-budget", type=int, default=9, help="未证完时最多调用多少次 lean_check/lean_query 后转入收尾提交（0 表示用满 30 次）")
    parser.add_argument("--allow-unverified-submit", action="store_true", help="是否在 lean_check 返回 proved 前就开放 submit 工具")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--context-window", type=int)
    parser.add_argument("--context-limit", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--new-round", action="store_true")
    args = parser.parse_args()
    if args.context_window is None:
        args.context_window = SMALL_CONTEXT_MODELS.get(args.model, CONTEXT_WINDOW)
    if args.context_limit is None:
        args.context_limit = (args.context_window - min(args.max_tokens, 16384)) * 9 // 10

    _install_windows_compat_if_needed()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600, max_retries=4)
    common = {"output_dir": args.output_dir}
    if args.data_dir:
        common["data_dir"] = args.data_dir
    if args.mode == "train":
        env = Env("lean_prover", mode="train", attempts=args.attempts, record=True, **common)
    else:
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
                "require_proved_before_submit": not args.allow_unverified_submit,
            },
        }
        env = Env("lean_prover", mode="test", meta=meta, new_round=args.new_round, **common)

    try:
        summary = env.run(make_solve(client, args, env), workers=args.workers)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        env.topic.close()


if __name__ == "__main__":
    main()
