"""Exercise each agent on recorded *training* responses without contacting a model.

Counts compatible tool sequences. Outputs are fixed regardless of the prompt, so
this checks protocol regressions only. Never used by either inference agent.
"""

from collections import Counter
import json
from types import SimpleNamespace as NS

from rsijudge import Env
from agent_v1 import run as baseline
from agent_v11 import run as candidate
from build_v11 import ASSETS, V9, read


class Replay:
    def __init__(self, row, tools):
        self.task_id, self.attempt = row["id"], 0
        self.tool_schemas = tools
        self.input = {
            "statement": row.get("statement", row["messages"][1]["content"]),
            "statement_zh": row.get("statement_zh", ""),
        }
        self.submitted = self.failed = False
        self.answer = None
        self.turns = iter(row["messages"][2:])
        self.turn = 0
        self.unsupported = []
        self.proved = None

    def create(self, *, tools, **kwargs):
        msg = next(self.turns)
        self.turn += 1
        assert msg["role"] == "assistant" and len(msg["tool_calls"]) == 1
        tc = msg["tool_calls"][0]
        name = tc["function"]["name"]
        if name not in [t["function"]["name"] for t in tools]:
            self.unsupported.append(name)
        args = tc["function"]["arguments"]
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        self.expected = name, args
        # Split arguments to also exercise streaming reconstruction.
        for i, piece in enumerate((args[: len(args) // 2], args[len(args) // 2 :])):
            part = NS(
                index=0,
                id=tc["id"] if not i else None,
                function=NS(name=name if not i else "", arguments=piece),
            )
            delta = NS(
                content="",
                tool_calls=[part],
                reasoning_content=msg.get("reasoning_content") if not i else None,
            )
            yield NS(choices=[NS(delta=delta, finish_reason="tool_calls" if i else None)])

    def call_tool(self, name, args):
        assert self.expected == (name, args)
        out = next(self.turns)
        assert out["role"] == "tool" and out["name"] == name
        if name == "lean_check" and json.loads(out["content"]).get("status") == "proved":
            self.proved = json.loads(args)["proof"]
        if name == "submit":
            self.answer = json.loads(args)
            self.submitted = True
        return out["content"]

    def save_messages(self, messages, **kwargs):
        assert sum(m["role"] == "assistant" for m in messages) == self.turn


def replay(module, env, paths):
    args = NS(
        base_url=module.PYTRIO_BASE_URL,
        no_thinking=False,
        allow_unverified_submit=False,
        max_turns=module.MAX_TURNS,
        soft_tool_budget=getattr(module, "DEFAULT_BUDGET", 9),
        context_limit=110000,
        context_window=131072,
        max_tokens=8192,
        temperature=0.6,
        top_p=0.95,
        model="local-fixture",
    )
    counts = Counter(rows=0, matched=0, menu_mismatch=0, unsubmitted=0, proof_mismatch=0)
    for path in paths:
        for row in read(path):
            counts["rows"] += 1
            task = Replay(row, env.tool_schemas)
            client = NS(chat=NS(completions=task))
            module.make_solve(client, args, env)(task)
            if task.unsupported:
                counts["menu_mismatch"] += 1
            elif not task.submitted:
                counts["unsubmitted"] += 1
            elif not task.proved or task.proved != task.answer.get("proof"):
                counts["proof_mismatch"] += 1
            else:
                counts["matched"] += 1
    return dict(counts)


if __name__ == "__main__":
    paths = [
        V9 / "sft_v6.jsonl.gz",
        ASSETS / "hard_goedel_verified_direct_v9.jsonl.gz",
        ASSETS / "hard_goedel_verified_subgoal_v9.jsonl.gz",
        ASSETS / "rl_v8_onpolicy_golden_trajs.jsonl.gz",
        ASSETS / "synth_v7_sft_trajs.jsonl.gz",
    ]
    env = Env("lean_prover", mode="train")
    try:
        for module in (baseline, candidate):
            print(module.__name__, replay(module, env, paths), flush=True)
    finally:
        env.topic.close()
