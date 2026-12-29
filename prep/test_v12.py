"""Offline V12 policy, SDK, transport and packaging regression tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import subprocess
import sys

from rsijudge import Env
from agent_v12 import run as agent
from check_round import diagnostics, verify_v12_inputs, records
from build_v12 import OUT, QUOTAS
from build_v11 import key, OUT as V11
from collections import Counter
import pack_and_upload_materials as pack
import paired_weights


ERROR = {"status": "error", "messages": [
    {"line": 3, "severity": "error", "text": "unsolved goals"},
    {"line": 1, "severity": "warning", "text": "warning"},
    {"line": 2, "severity": "error", "text": "Unknown identifier abc"},
]}
BAD = ("lean_check", {"proof": "skip\nexact abc\nskip"})
OK = ("lean_check", {"proof": "rfl"})
QUERY = ("lean_query", {"code": "#check Eq.refl"})
SUBMIT = ("submit", {"proof": "rfl"})
EMPTY = (None, None)


def run_case(seq, path=None, *, budget=12, max_turns=20, real_env=None, problem=None):
    env = real_env or Env("lean_prover", mode="train")
    task = problem or env.task({"statement": "theorem demo : 0 = 0 := by sorry"}, task_id="demo")
    args = NS(model="offline", base_url=agent.PYTRIO_BASE_URL, context_limit=110592,
              context_window=131072, max_tokens=8192, no_thinking=False, max_turns=max_turns,
              soft_tool_budget=budget, temperature=0.6, top_p=0.95)
    requests = []
    choices = iter(seq)

    def stream(**kwargs):
        requests.append(kwargs)
        name, args = next(choices)
        if not name:
            yield NS(choices=[NS(delta=NS(content="", tool_calls=None, reasoning_content="trace"),
                                 finish_reason="length")])
            return
        assert name in [tool["function"]["name"] for tool in kwargs["tools"]]
        raw = args if isinstance(args, str) else json.dumps(args)
        for i, part in enumerate((raw[:3], raw[3:])):
            tc = NS(index=0, id=None if i else f"id_{len(requests)}",
                    function=NS(name=None if i else name, arguments=part))
            yield NS(choices=[NS(delta=NS(content=None, tool_calls=[tc]),
                                 finish_reason="tool_calls" if i else None)])

    dispatch = task.call_tool

    def mock_tool(name, args):
        if name == "lean_check" and "proof" in agent.as_object(args):
            return json.dumps({"status": "proved"} if json.loads(args)["proof"] == "rfl" else ERROR)
        if name == "lean_query":
            return '{"messages":[]}'
        return dispatch(name, args)

    client = NS(chat=NS(completions=NS(create=stream)))
    if real_env:
        agent.make_solve(client, args, env)(task)
    else:
        fake = NS(store=NS(root=path) if path else None)
        with patch.object(task, "call_tool", mock_tool):
            agent.make_solve(client, args, fake)(task)
        env.topic.close()
    return task.to_record(), requests


class V12Tests(unittest.TestCase):
    def test_disjoint_frozen_pairs(self):
        pairs, hashes = paired_weights.paired_split(V11 / "eval60/train.jsonl")
        pilot = {r["id"] for r in records(V11 / "smoke12/train.jsonl")}
        self.assertEqual(len(pairs), 96)
        self.assertEqual(set(hashes), {"v11", "v12"})
        for i in range(0, 96, 2):
            a, b = pairs[i:i+2]
            problem, arm = a["id"].rsplit("_", 1)
            self.assertNotIn(problem, pilot)
            self.assertEqual(arm, "v12" if i % 4 else "v11")
            self.assertEqual(b["id"], problem + ("_v11" if arm == "v12" else "_v12"))
            self.assertEqual(a, {**b, "id": a["id"]})

    def test_training_label_digests_match_submission_and_check(self):
        from audit_v12_labels import label
        row = {"statement":"theorem demo : 0 = 0 := by sorry", "id":"demo"}
        def target(name, arg):
            action = {"function":{"name":name,"arguments":json.dumps(arg)}}
            return label({**row, "messages":[{"tool_calls":[action]}]})
        self.assertEqual(target(*OK), target(*SUBMIT))
        self.assertEqual(target(*QUERY)[1], "lean_query")
        with self.assertRaises(ValueError):
            target("submit", {"proof":"sorry"})
        with self.assertRaises(ValueError):
            target("lean_query", {"code":"#check Eq.refl\n#check False"})

    def test_repeated_proof_changes_view_keeps_official_call_and_raw_history(self):
        rec, req = run_case([BAD, BAD, OK, SUBMIT])
        self.assertEqual(rec["stats"]["repeat_checks"], 1)
        self.assertEqual(rec["stats"]["pivots"], 1)
        self.assertEqual(sum(m["role"] == "assistant" for m in rec["messages"]), 4)
        self.assertIn("第 2 行", req[1]["messages"][-1]["content"])
        self.assertIn("同一份证明", req[2]["messages"][-1]["content"])
        self.assertEqual(len(req[2]["messages"]), 2)
        self.assertIsNone(req[2]["extra_body"])
        self.assertEqual(req[3]["tools"][0]["function"]["name"], "submit")
        self.assertEqual(req[3]["extra_body"], {"enable_thinking": False})
        self.assertTrue(rec["stats"]["submitted_proved_verbatim"])

    def test_proof_indentation_and_independent_histories(self):
        a, b = agent.Progress(), agent.Progress()
        for proof in ("a\n b", "a\n  b"):
            a.observe("lean_check", {"proof": proof}, ERROR)
        self.assertEqual(len(a.proofs), 2)
        self.assertEqual((b.used, len(b.proofs), a.repeated), (0, 0, 0))

    def test_incomplete_and_long_diagnostics(self):
        goal = {"status": "incomplete", "goals": [{"goal": "⊢ True"}]}
        self.assertIn("⊢ True", agent.reason(goal, "sorry")[1])
        err = {"messages": [{"severity": "error", "text": "unsolved goals" + "x"*4000 + "⊢ False"}]}
        issue = agent.reason(err, "")[1]
        self.assertIn("⊢ False", issue)
        self.assertLess(len(issue), 400)

    def test_query_then_repair_without_interleaved_lookup(self):
        _, req = run_case([QUERY, BAD, QUERY, OK, SUBMIT])
        self.assertEqual(len(req[1]["tools"]), 1)
        self.assertEqual(len(req[2]["tools"]), 2)
        self.assertEqual(len(req[3]["tools"]), 1)

    def test_truncation_and_bad_json(self):
        rec, req = run_case([EMPTY, ("lean_check", '{"proof":'), OK, SUBMIT])
        self.assertEqual(rec["stats"]["invalid_checks"], 1)
        self.assertEqual(rec["stats"]["truncated_replies"], 1)
        self.assertEqual(req[1]["extra_body"], {"enable_thinking": False})
        self.assertIn("参数", req[2]["messages"][-1]["content"])
        self.assertIsNone(req[2]["extra_body"])
        self.assertEqual(rec["messages"][2]["reasoning_content"], "trace")
        self.assertTrue(rec["stats"]["submitted_proved_verbatim"])

    def test_reasoning_only_turn_stays_out_of_visible_history(self):
        rec, req = run_case([EMPTY, BAD, OK, SUBMIT])
        self.assertEqual(rec["messages"][2]["content"], "")
        self.assertEqual(rec["messages"][2]["reasoning_content"], "trace")
        self.assertEqual(req[2]["messages"][2]["tool_calls"][0]["id"], "id_2")
        self.assertEqual(agent.transport_view([rec["messages"][2]])[0]["content"], "(no visible output)")
        self.assertEqual(rec["messages"][2]["content"], "")
        for sent in req:
            for msg in sent["messages"]:
                self.assertTrue(msg.get("content") or msg.get("tool_calls"))
                self.assertNotIn("reasoning_content", msg)

    def test_invalid_block_stays_dropped_after_repair_and_budget(self):
        rec, req = run_case([("lean_check", '{"proof":'), BAD, SUBMIT], budget=2)
        self.assertEqual(len(req[1]["messages"]), 2)
        self.assertIsNone(req[1]["extra_body"])
        self.assertEqual(req[2]["messages"][2]["tool_calls"][0]["id"], "id_2")
        self.assertEqual(rec["messages"][2]["tool_calls"][0]["function"]["arguments"], '{"proof":')
        self.assertEqual(rec["stats"]["revision"], "12.1")

    def test_repeat_then_lookup_retains_only_new_turn(self):
        rec, req = run_case([BAD, BAD, QUERY, OK, SUBMIT])
        self.assertEqual(req[3]["messages"][2]["tool_calls"][0]["id"], "id_3")
        self.assertEqual(req[4]["messages"][2]["tool_calls"][0]["id"], "id_4")
        self.assertTrue(rec["stats"]["submitted_proved_verbatim"])

    def test_no_automatic_submission(self):
        rec, _ = run_case([OK, EMPTY, EMPTY], max_turns=1)
        self.assertIsNone(rec["submission"])
        rec, _ = run_case([OK, ("submit", {"proof": "sorry"})])
        self.assertEqual(rec["submission"]["proof"], "sorry")
        self.assertFalse(rec["stats"]["submitted_proved_verbatim"])

    def test_budget_and_final_retry(self):
        rec, req = run_case([BAD, ("submit", {}), SUBMIT], budget=1)
        self.assertEqual(rec["stats"]["final_reason"], "budget")
        self.assertEqual(len(req), 3)
        self.assertEqual(rec["submission"]["proof"], "rfl")
        self.assertEqual(req[2]["extra_body"], {"enable_thinking": False})

    def test_context_and_request_log(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec, req = run_case([BAD] * 4 + [OK, SUBMIT], root)
            self.assertEqual(len(req), 6)
            (root / "trajectories.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf8")
            self.assertEqual(verify_v12_inputs(root), 6)
            path = root / "folded_requests.jsonl"
            data = path.read_bytes()
            for raw, sent in zip(data.splitlines(), req, strict=True):
                obj = json.loads(raw)
                for a, b in [("request_messages", "messages"), ("tools", "tools"),
                             ("extra_body", "extra_body"), ("max_tokens", "max_tokens")]:
                    self.assertEqual(obj[a], sent[b])
            path.write_bytes(data.split(b"\n", 1)[1])
            with self.assertRaises(ValueError):
                verify_v12_inputs(root)

    def test_repeat_diagnostics_are_within_one_attempt(self):
        check = {"name": "lean_check", "arguments": json.dumps(BAD[1]), "output": ERROR}
        record = {"official_tool_calls": [check, check], "stats": {}}
        self.assertEqual(diagnostics(record)["repeat_checks"], 1)
        self.assertEqual(diagnostics(record)["distinct_checks"], 1)

    def test_argument_truncation_is_not_a_length_finish(self):
        rec = {"official_tool_calls": [{"name": "lean_check", "arguments": '{"proof":"unfinished',
                                        "output": {"error": {"code": "INVALID_ARGUMENT"}}}],
               "stats": {"truncated_replies": 0}}
        counts = diagnostics(rec)
        self.assertEqual(counts["malformed_check_json"], 1)
        self.assertEqual(counts["invalid_checks"], 1)
        self.assertEqual(counts["truncated_replies"], 0)

    def test_generated_actions_are_held_out_and_masked(self):
        hold = {key(row["statement"]) for row in records(V11 / "eval60/train.jsonl")}
        samples = list(records(OUT / "train_sft.jsonl"))
        self.assertEqual(len(hold), 60)
        self.assertEqual(Counter(r["kind"] for r in samples), QUOTAS)
        self.assertTrue(hold.isdisjoint(key(r["statement"]) for r in samples))
        for row in samples:
            ms = row["messages"]
            self.assertEqual(ms[0]["content"], agent.system_prompt())
            self.assertEqual([i for i, m in enumerate(ms)
                              if m["role"] == "assistant" and not m.get("skip_loss")], [len(ms)-1])
            action = ms[-1]["tool_calls"][0]["function"]
            self.assertIn(action["name"], row["tool_names"])
            if row["kind"] == "pivot":
                self.assertEqual(len(ms), 3)
                self.assertIn("同一份证明", ms[1]["content"])
            if row["kind"] == "submit":
                self.assertEqual(ms[-2]["content"], agent.PROVED_REMINDER)
                self.assertEqual(ms[-4]["tool_calls"][0]["function"]["arguments"], action["arguments"])

    def test_packaged_agent_runs_standalone(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "r_offline"
            root.mkdir()
            rec, _ = run_case([OK, SUBMIT], root)
            meta = {"agent": {"version": "v12"}, "model_id": "fixture", "sampling": {}}
            rec.update(model_id="fixture", meta=meta)
            (root / "trajectories.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf8")
            cfg = {**meta, "code_and_prompt_sha256": agent.fingerprint()}
            (root / "inference.json").write_text(json.dumps(cfg), encoding="utf8")
            argv = ["pack", "--agent", "v12", "--round-dir", str(root), "--model-id", "fixture",
                    "--swanlab", "https://swanlab.cn/example", "--training-data", "fixture"]
            with patch("sys.argv", argv), patch.object(pack, "audit", return_value={"ok": True}):
                self.assertEqual(pack.main(), 0)
            with ZipFile(root / "materials-v12.zip") as z:
                z.extractall(root / "unpacked")
            run = root / "unpacked/agent/run.py"
            output = subprocess.check_output([sys.executable, str(run), "--help"], cwd=tmp, encoding="utf8")
            self.assertIn("v12", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
