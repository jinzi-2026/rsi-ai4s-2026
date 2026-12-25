"""Local-only regression tests. No platform or sampling service."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from rsijudge import Env
from rsijudge.trajectory import validate_trajectories
from agent_v1 import run as old
from agent_v11 import run as new
from build_v11 import OUT, key
from check_round import audit, diagnostics
from eval_bench50 import read_summary, scorecard
import pack_and_upload_materials as pack


def choice(name, args=None):
    calls = None
    if name:
        calls = [NS(id="c1", function=NS(name=name, arguments=json.dumps(args)))]
    return NS(
        message=NS(content="", tool_calls=calls, reasoning_content="trace"),
        finish_reason="tool_calls" if name else "length",
    )


OK = choice("lean_check", {"proof": "rfl"})
SUBMIT = choice("submit", {"proof": "rfl"})
BAD_SUBMIT = choice("submit", {})
LOOKUP = choice("lean_query", {"code": "#check Nat.add_comm"})
INVALID = choice("lean_check", {})
EMPTY = choice(None)


def exercise(module, replies, *, budget=9, turns=20):
    """Replay assistant responses. Use SDK validation and submit, fixture success for rfl only."""
    env = Env("lean_prover", mode="train")
    task = env.task({"statement": "theorem demo : 0 = 0 := by sorry"}, task_id="demo")
    options = NS(
        base_url=module.PYTRIO_BASE_URL,
        no_thinking=False,
        max_turns=turns,
        soft_tool_budget=budget,
        allow_unverified_submit=False,
    )
    menus, reminders = [], []
    responses = iter(replies)

    def ask(_, args, messages, tools, *a, **kw):
        menus.append([x["function"]["name"] for x in tools])
        reminders.append(messages[-1]["content"])
        return next(responses), 123

    def call(name, arguments):
        if name == "lean_check" and json.loads(arguments).get("proof") == "rfl":
            return '{"status":"proved"}'
        if name == "lean_query":
            return '{"messages":[]}'
        return dispatch(name, arguments)

    dispatch = task.call_tool
    with patch.object(module, "ask", ask), patch.object(task, "call_tool", call):
        module.make_solve(None, options, env)(task)
    env.topic.close()
    return task.to_record(), menus, reminders


class AgentTests(unittest.TestCase):
    def test_legacy_end_turn_drops_verified_answer(self):
        seq = [OK, SUBMIT]
        before, _, _ = exercise(old, seq, turns=1)
        after, menus, notices = exercise(new, seq, turns=1)
        self.assertIsNone(before["submission"])
        self.assertEqual(after["submission"], {"proof": "rfl"})
        self.assertEqual(menus[-1], ["submit"])
        self.assertEqual(notices[-1], new.PROVED_REMINDER)
        self.assertTrue(after["stats"]["submitted_proved_verbatim"])

    def test_invalid_submit_retry_at_budget(self):
        seq = [INVALID] * 9 + [BAD_SUBMIT, SUBMIT]
        before, _, _ = exercise(old, seq)
        after, menus, _ = exercise(new, seq)
        self.assertIsNone(before["submission"])
        self.assertEqual(after["submission"], {"proof": "rfl"})
        self.assertEqual(menus[-2:], [["submit"], ["submit"]])
        self.assertFalse(after["stats"]["submitted_proved_verbatim"])

    def test_repeated_lookup_pauses_then_returns(self):
        _, menus, _ = exercise(new, [LOOKUP, LOOKUP, INVALID, OK, SUBMIT])
        self.assertIn("lean_query", menus[1])
        self.assertEqual(menus[2], ["lean_check"])
        self.assertIn("lean_query", menus[3])

    def test_proved_after_two_truncations(self):
        seq = [EMPTY, EMPTY, OK, EMPTY, SUBMIT]
        before, _, _ = exercise(old, seq)
        after, _, notices = exercise(new, seq)
        self.assertIsNone(before["submission"])
        self.assertEqual(notices[-1], new.PROVED_REMINDER)
        self.assertTrue(after["stats"]["submitted_proved_verbatim"])

    def test_no_automatic_submission_or_rewrite(self):
        row, _, _ = exercise(new, [OK, EMPTY, EMPTY])
        self.assertIsNone(row["submission"])
        row, _, _ = exercise(new, [OK, choice("submit", {"proof": "sorry"})])
        self.assertEqual(row["submission"]["proof"], "sorry")
        self.assertFalse(row["stats"]["submitted_proved_verbatim"])

    def test_budget_zero_means_thirty(self):
        row, menus, _ = exercise(new, [INVALID] * 30 + [SUBMIT], budget=0, turns=32)
        self.assertEqual(menus[-1], ["submit"])
        self.assertEqual(row["stats"]["tool_calls_by_name"]["lean_check"], 30)

    def test_original_messages_intact(self):
        raw = [
            {
                "role": "assistant",
                "reasoning_content": "trace",
                "tool_calls": [{"function": {"name": "lean_check", "arguments": '{"proof":'}}],
            },
            {"role": "tool", "content": "start" + "x" * 60000 + "end"},
        ]
        request, est, changed = new.to_request(raw, [], 8000)
        self.assertTrue(changed)
        self.assertLess(est, 8000)
        self.assertEqual(raw[0]["reasoning_content"], "trace")
        self.assertNotIn("reasoning_content", request[0])
        self.assertEqual(request[0]["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertTrue(request[-1]["content"].endswith("end"))
        self.assertGreater(len(raw[-1]["content"]), 60000)

    def test_sdk_rejects_sorry_even_when_submission_accepted(self):
        # Actual SDK train run: schema acceptance is not proof verification.
        with TemporaryDirectory() as d:
            path = Path(d)
            rows = [{"id": "demo", "statement": "theorem demo : 0 = 0 := by sorry"}]
            (path / "train.jsonl").write_text(json.dumps(rows[0]), encoding="utf8")
            env = Env("lean_prover", mode="train", data_dir=d, output_dir=d, record=True, attempts=2)
            args = NS(base_url=new.PYTRIO_BASE_URL, no_thinking=False, max_turns=1, soft_tool_budget=1)
            stream = [(INVALID, 2), (choice("submit", {"proof": "sorry"}), 3)] * 2
            with patch.object(new, "ask", side_effect=stream):
                summary = env.run(new.make_solve(None, args, env), workers=1)
            file = env.store.trajectories_path
            self.assertEqual(validate_trajectories(file, expected=2), [])
            self.assertEqual(scorecard(rows, 2, summary, file)["verified_successes"], 0)
            self.assertEqual(read_summary(json.dumps(summary)), summary)
            with self.assertRaises(ValueError):
                scorecard(rows, 2, {**summary, "failed": 1}, file)
            with self.assertRaises(ValueError):
                read_summary("missing")
            env.topic.close()


class AuditTests(unittest.TestCase):
    def test_proved_changed_and_repeat_queries(self):
        query = {"name": "lean_query", "arguments": {"code": "#check Nat.add_comm"}, "output": {}}
        check = {"name": "lean_check", "arguments": '{"proof":"rfl"}', "output": {"status": "proved"}}
        row = {"submission": {"proof": "sorry"}, "official_tool_calls": [query, query, check], "stats": {}}
        counts = diagnostics(row)
        self.assertEqual(counts["proved_not_copied"], 1)
        self.assertEqual(counts["repeat_queries"], 1)
        self.assertEqual(counts["checked_proved"], 1)
        self.assertEqual(counts["query_only"], 0)

    def test_coverage_and_packaging(self):
        with TemporaryDirectory() as d:
            root = Path(d) / "r_fixture"
            root.mkdir()
            path = root / "trajectories.jsonl"
            meta = {"agent": {"version": "v11"}, "model_id": "fixture", "sampling": {}}

            def mock_record(n):
                return (
                    json.dumps(
                        {
                            "topic": "lean_prover",
                            "round_id": root.name,
                            "task_id": f"test_{n // 8 + 1:03}",
                            "attempt": n % 8,
                            "input": {},
                            "versions": {},
                            "messages": [{"role": "assistant"}],
                            "official_tool_calls": [],
                            "submission": None,
                            "stats": {},
                            "started_at": "",
                            "finished_at": "",
                            "submitted": True,
                            "model_id": "fixture",
                            "meta": meta,
                        }
                    )
                    + "\n"
                )

            path.write_text("".join(mock_record(n) for n in range(799)), encoding="utf8")
            (root / "unconfirmed.jsonl").write_text(mock_record(799), encoding="utf8")
            self.assertEqual(audit(root)["pending_missing"], ["test_100#7"])
            original = path.read_bytes()
            for n in (0, 800):
                path.write_bytes(original + mock_record(n).encode())
                self.assertFalse(audit(root)["ok"])
            path.write_bytes(original + mock_record(799).encode())
            self.assertTrue(audit(root)["ok"])
            digest = hashlib.sha256(Path(new.__file__).read_bytes() + new.SYSTEM_PROMPT.encode()).hexdigest()
            (root / "inference.json").write_text(
                json.dumps({**meta, "code_and_prompt_sha256": digest}), encoding="utf8"
            )
            argv = [
                "pack",
                "--agent",
                "v11",
                "--round-dir",
                str(root),
                "--model-id",
                "fixture",
                "--swanlab",
                "https://swanlab.cn/example",
                "--training-data",
                "fixture",
            ]
            with patch("sys.argv", argv):
                self.assertEqual(pack.main(), 0)
            with ZipFile(root / "materials-v11.zip") as z:
                self.assertIn("agent/inference.json", z.namelist())
                self.assertEqual(z.read("agent/run.py"), Path(new.__file__).read_bytes())
                self.assertEqual(z.read("trajectories.jsonl"), path.read_bytes())

    def test_split_and_label_policy(self):
        def rows(name):
            return [json.loads(line) for line in (OUT / name).read_text(encoding="utf8").splitlines()]

        held = {key(r["statement"]) for r in rows("eval60/train.jsonl")}
        train = rows("train_sft.jsonl")
        self.assertEqual(len(held), 60)
        self.assertEqual(len(train), 192)
        self.assertTrue(held.isdisjoint(key(r["statement"]) for r in train))
        for r in train:
            ms = r["messages"]
            self.assertEqual(ms[0]["content"], new.system_prompt())
            self.assertTrue(all(m["skip_loss"] for m in ms[:-1] if m["role"] == "assistant"))
            self.assertFalse(ms[-1].get("skip_loss"))
            self.assertIn(ms[-1]["tool_calls"][0]["function"]["name"], r["tool_names"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
