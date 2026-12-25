import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import re
import sys
import textwrap
import time
from pathlib import Path
sys.path.insert(0, os.environ["SEED_PKG_DIR"])
from exact_repl_verifier import ExactReplPool, HEADER, proof_problem, theorem_name
WORKER_ID = int(sys.argv[1])
MODEL_DIR = sys.argv[2]
MODEL_TAG = sys.argv[3]
TEMP = float(sys.argv[4])
MODE = sys.argv[5]  # "blind_repair" or "hybrid_subgoal"
WORK_DIR = Path(os.environ["WORK_DIR"])
SEED_PKG_DIR = Path(os.environ["SEED_PKG_DIR"])
SYSTEM_PROMPT = (SEED_PKG_DIR / "system.md").read_text(encoding="utf-8").strip()
DEADLINE = int(os.environ["JOB_DEADLINE"])
START_TS = int(os.environ["JOB_START_EPOCH"])
RNG = random.Random(20261221 + 97 * WORKER_ID)
OUT_JSONL = WORK_DIR / f"worker_{WORKER_ID}_trajs.jsonl"
HARD_JSONL = WORK_DIR / f"worker_{WORKER_ID}_hard_rl.jsonl"
STATS_JSON = WORK_DIR / f"worker_{WORKER_ID}_stats.json"
FENCE_RE = re.compile(r"```(?:lean4?)\s*\n(.*?)```", re.S | re.I)
DOC_COMMENT_RE = re.compile(r"/--.*?-/", re.S)
MOD_DOC_RE = re.compile(r"/-!.*?-/", re.S)
TACTIC_PERTURBATIONS = [
 (r"\bnlinarith\b(?:\s*\[[^\]]*\])?", "linarith"),
 (r"\blinarith\b(?:\s*\[[^\]]*\])?", "ring"),
 (r"\bfield_simp\b(?:\s*\[[^\]]*\])?", "simp"),
 (r"\bomega\b", "norm_num"),
 (r"\bnorm_num\b(?:\s*\[[^\]]*\])?", "rfl"),
 (r"\bring_nf\b", "rfl"),
 (r"\bring\b", "rfl"),
 (r"\bpositivity\b", "norm_num"),
]
def wlog(msg: str) -> None:
 print(f"[W{WORKER_ID}:{MODEL_TAG} +{int(time.time()-START_TS)}s] {msg}", flush=True)
def time_left() -> float:
 return float(DEADLINE - time.time())
def format_contest_user(stmt: str, stmt_zh: str) -> str:
 zh = (stmt_zh or "").strip() or "（无中文题面）"
 return f"题目：{zh}\n\nLean 定理陈述（你只写 `:= by` 之后的证明）：\n```lean\n{stmt}\n```"
def make_tc(cid: str, name: str, args: dict) -> dict:
 return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
def clean_reasoning(raw_before_fence: str) -> str:
 s = (raw_before_fence or "").replace("<think>", "").replace("</think>", "").strip()
 s = re.sub(r"\n{3,}", "\n\n", s)
 if len(s) > 2600:
  s = s[:1400].rstrip() + "\n...\n" + s[-1000:].lstrip()
 return s
def extract_think_and_tactics(raw_text: str, stmt: str) -> tuple[str, str]:
 if not raw_text:
  return "", ""
 matches = list(FENCE_RE.finditer(raw_text))
 if not matches:
  return "", ""
 last_m = matches[-1]
 think_txt = clean_reasoning(raw_text[: last_m.start()])
 blk = last_m.group(1)
 blk = DOC_COMMENT_RE.sub(" ", blk)
 blk = MOD_DOC_RE.sub(" ", blk)
 lines = [
  ln for ln in blk.splitlines()
  if not ln.strip().startswith(("import ", "set_option maxHeartbeats", "open Real Nat Finset BigOperators"))
 ]
 cleaned = "\n".join(lines).strip()
 tname = theorem_name(stmt)
 body = ""
 if tname:
  decl_m = re.search(rf"\b(?:theorem|lemma)\s+{re.escape(tname)}\b", cleaned)
  if decl_m:
   tail = cleaned[decl_m.end() :]
   by_m = re.search(r":=\s*by\b", tail)
   if by_m:
    body = tail[by_m.end() :]
 if not body:
  if not re.search(r"\b(?:theorem|lemma)\b", cleaned):
   body = re.sub(r"^\s*by\b\s*", "", cleaned)
  else:
   all_by = list(re.finditer(r":=\s*by\b", cleaned))
   if all_by:
    body = cleaned[all_by[-1].end() :]
 body = body.strip("\n")
 if not body.strip():
  return think_txt, ""
 tactic_proof = textwrap.dedent(body).strip()
 return think_txt, tactic_proof
def build_round1_prompt(tok, stmt: str) -> str:
 tname = theorem_name(stmt) or "target"
 msg = (
  f"Complete the following Lean 4 (v4.36.0, Mathlib v4.36.0) theorem proof:\n\n"
  f"```lean4\n{HEADER}{stmt}\n```\n\n"
  f"First provide a concise, structured proof plan (key intermediate `have` claims and closing tactics). "
  f"Then output the complete Lean 4 code block proving `{tname}` using a single `:= by` tactic block "
  f"(put any helper claims inside `:= by` as `have ... := by ...`, do not add top-level `lemma`/`import`, "
  f"and do not use backticks `` ` ``, string quotes `\"`, or `sorry`; in Mathlib v4.36.0 fraction inequality "
  f"lemmas carry subscript `₀` such as `div_le_div_iff₀`, `le_div_iff₀`, `div_le_iff₀`)."
 )
 return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
def build_repair_prompt(tok, stmt: str, prev_proof: str, check_out: dict) -> str:
 tname = theorem_name(stmt) or "target"
 compact_fb = {
  "status": check_out.get("status"),
  "messages": (check_out.get("messages") or [])[:4],
  "goals": (check_out.get("goals") or [])[:4],
 }
 msg = (
  f"We are proving the following Lean 4 (v4.36.0, Mathlib v4.36.0) theorem:\n\n"
  f"```lean4\n{HEADER}{stmt}\n```\n\n"
  f"A previous tactic proof attempt (after `:= by`) was:\n"
  f"```lean4\n{prev_proof}\n```\n\n"
  f"Running `lean_check` returned:\n"
  f"```json\n{json.dumps(compact_fb, ensure_ascii=False)}\n```\n\n"
  f"First concisely diagnose the exact compiler error or remaining subgoal(s) and plan the fix. "
  f"Then output the corrected complete Lean 4 code block proving `{tname}` inside `:= by` "
  f"(no `sorry`, no top-level `lemma`/`import`, no backticks `` ` `` or quotes `\"`)."
 )
 return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
def make_sft_record(rec_id: str, source: str, stmt: str, stmt_zh: str, turns: list[tuple[str, str, dict]], skip_submit: bool) -> dict:
 msgs = [
  {"role": "system", "content": SYSTEM_PROMPT},
  {"role": "user", "content": format_contest_user(stmt, stmt_zh)},
 ]
 final_proof = turns[-1][1]
 for idx, (think_txt, p_txt, ck_out) in enumerate(turns, 1):
  cid = f"call_{rec_id}_{idx}"
  ast_msg = {
   "role": "assistant",
   "content": "",
   "tool_calls": [make_tc(cid, "lean_check", {"proof": p_txt})],
  }
  if think_txt:
   ast_msg["reasoning_content"] = think_txt
  msgs.append(ast_msg)
  msgs.append({"role": "tool", "tool_call_id": cid, "name": "lean_check", "content": json.dumps(ck_out, ensure_ascii=False)})
 cid_sub = f"call_{rec_id}_sub"
 sub_msg = {
  "role": "assistant",
  "content": "",
  "skip_loss": skip_submit,
  "tool_calls": [make_tc(cid_sub, "submit", {"proof": final_proof})],
 }
 msgs.append(sub_msg)
 msgs.append({
  "role": "tool",
  "tool_call_id": cid_sub,
  "name": "submit",
  "content": json.dumps({"status": "accepted", "proof": final_proof, "message": "证明已记录，本题交互结束。"}, ensure_ascii=False),
 })
 return {
  "id": rec_id,
  "source": source,
  "worker": WORKER_ID,
  "teacher": MODEL_TAG,
  "num_turns": len(turns),
  "messages": msgs,
 }
def make_skeleton_or_error(gold: str) -> list[str]:
 out = []
 lines = gold.splitlines()
 for idx in range(len(lines) - 1, 0, -1):
  s = lines[idx].strip()
  if s and not s.startswith("--") and s != "sorry":
   ind = lines[idx][: len(lines[idx]) - len(lines[idx].lstrip())]
   cand = "\n".join(lines[:idx] + [ind + "sorry"])
   if cand.strip() != gold.strip():
    out.append(cand)
    break
 rules = list(TACTIC_PERTURBATIONS)
 RNG.shuffle(rules)
 for pat, rep in rules:
  ms = list(re.finditer(pat, gold))
  if ms:
   m = ms[-1]
   cand = gold[: m.start()] + rep + gold[m.end() :]
   if cand.strip() != gold.strip():
    out.append(cand)
    break
 return out
def main() -> int:
 with gzip.open(os.environ["SEED_GZ"], "rt", encoding="utf-8") as gf:
  all_seeds = [json.loads(ln) for ln in gf if ln.strip()]
 p12 = [s for s in all_seeds if s["priority"] in (1, 2)]
 p3 = [s for s in all_seeds if s["priority"] == 3]
 num_workers = max(1, int(os.environ.get("NUM_WORKERS", "4")))
 p3_shard = [s for idx, s in enumerate(p3) if idx % num_workers == WORKER_ID]
 RNG.shuffle(p12)
 RNG.shuffle(p3_shard)
 work_queue = p12 + p3_shard
 wlog(f"Loaded seeds: priority12={len(p12)} p3_shard={len(p3_shard)}/{len(p3)} (nw={num_workers}) total_queue={len(work_queue)}")
 tc_dir = os.environ["LEAN_TOOLCHAIN_DIR"]
 pool = ExactReplPool(
  lake="DIRECT",
  repl_bin=os.environ["REPL_BIN"],
  workspace=os.environ["MATHLIB_WS"],
  size=4,
  timeout=35.0,
  env_extra={
   "LEAN_SYSROOT": tc_dir,
   "LD_LIBRARY_PATH": os.path.join(tc_dir, "lib", "lean") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
   "PATH": os.path.join(tc_dir, "bin") + ":" + os.environ.get("PATH", ""),
  },
 )
 from transformers import AutoTokenizer
 from vllm import LLM, SamplingParams
 tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
 llm = LLM(
  model=MODEL_DIR,
  dtype="bfloat16",
  gpu_memory_utilization=0.86,
  max_model_len=12288,
  enable_prefix_caching=True,
  trust_remote_code=True,
 )
 smoke_out = llm.generate(["theorem t : 1 = 1 := by"], SamplingParams(max_tokens=4, temperature=0.0), use_tqdm=False)
 assert smoke_out and smoke_out[0].outputs is not None, "vLLM generate smoke test failed"
 wlog("vLLM + 4-REPL pool + use_tqdm=False smoke ready!")
 stats = {
  "worker_id": WORKER_ID,
  "teacher": MODEL_TAG,
  "mode": MODE,
  "problems_processed": 0,
  "problems_solved": 0,
  "direct_trajs": 0,
  "multiturn_repair_trajs": 0,
  "guided_subgoal_trajs": 0,
  "repl_checks": 0,
 }
 def save_stats() -> None:
  stats["elapsed_s"] = int(time.time() - START_TS)
  STATS_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
 def verify_batch(pairs: list[tuple[str, str, bool]]) -> list[dict]:
  stats["repl_checks"] += len(pairs)
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
   return list(ex.map(lambda x: pool.lean_check(x[0], x[1], allow_sorry=x[2]), pairs))
 fout = OUT_JSONL.open("a", encoding="utf-8")
 fhard = HARD_JSONL.open("a", encoding="utf-8")
 try:
  if MODE == "hybrid_subgoal":
   t1_with_gold = [s for s in p12 if s.get("reference_proof") and s["source"] == "official_train"]
   wlog(f"Running Guided Subgoal/Repair Rationalization on {len(t1_with_gold)} official_train tasks...")
   g_chunk = 16
   for gi in range(0, len(t1_with_gold), g_chunk):
    if time_left() < 1200:
     break
    sub = t1_with_gold[gi : gi + g_chunk]
    prep_items = []
    for s in sub:
     g_ok = pool.lean_check(s["statement"], s["reference_proof"], allow_sorry=False)
     stats["repl_checks"] += 1
     if g_ok.get("status") != "proved":
      continue
     for v_idx, cand in enumerate(make_skeleton_or_error(s["reference_proof"])):
      ck = pool.lean_check(s["statement"], cand, allow_sorry=True)
      stats["repl_checks"] += 1
      if ck.get("status") in ("error", "incomplete"):
       prep_items.append((s, v_idx, cand, ck))
    if not prep_items:
     continue
    prompts = [build_repair_prompt(tok, it[0]["statement"], it[2], it[3]) for it in prep_items]
    sp = SamplingParams(n=3, temperature=TEMP, top_p=0.95, max_tokens=4096, seed=1000 + gi)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    cand_checks = []
    meta = []
    for (s, v_idx, broken_pf, broken_ck), ro in zip(prep_items, outs):
     for o_idx, o in enumerate(ro.outputs):
      th, pf = extract_think_and_tactics(o.text, s["statement"])
      if pf and pf.strip() != broken_pf.strip() and not proof_problem(pf, allow_sorry=False):
       cand_checks.append((s["statement"], pf, False))
       meta.append((s, v_idx, o_idx, broken_pf, broken_ck, th, pf))
    if cand_checks:
     ck_res = verify_batch(cand_checks)
     seen_key = set()
     for (s, v_idx, o_idx, broken_pf, broken_ck, th, pf), r_ok in zip(meta, ck_res):
      key = (s["id"], v_idx)
      if r_ok.get("status") == "proved" and th and key not in seen_key:
       seen_key.add(key)
       init_think = (
        "先搭建证明主干并用 `lean_check` 检查局部策略或子目标。"
        if broken_ck.get("status") == "incomplete"
        else "先尝试直接闭合目标，并用 `lean_check` 检查编译器反馈。"
       )
       rec = make_sft_record(
        f"w{WORKER_ID}_gsub_{s['id']}_{v_idx}",
        f"{s['source']}_teacher_guided_repair",
        s["statement"],
        s.get("statement_zh", ""),
        [(init_think, broken_pf, broken_ck), (th, pf, r_ok)],
        skip_submit=(RNG.random() < 0.75),
       )
       fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
       stats["guided_subgoal_trajs"] += 1
     fout.flush()
    save_stats()
    wlog(f"Guided subgoal progress {min(gi+g_chunk, len(t1_with_gold))}/{len(t1_with_gold)} guided_trajs={stats['guided_subgoal_trajs']}")
  pass_idx = 0
  batch_sz = 16
  while time_left() > 900:
   pass_idx += 1
   cur_temp = min(1.0, TEMP + 0.06 * (pass_idx - 1))
   n_r1 = 6 if pass_idx == 1 else 4
   wlog(f"Starting blind+repair pass #{pass_idx} (temp={cur_temp:.2f}, n_r1={n_r1}) time_left={time_left():.0f}s")
   if pass_idx > 1:
    RNG.shuffle(work_queue)
   for bi in range(0, len(work_queue), batch_sz):
    if time_left() <= 900:
     break
    chunk = work_queue[bi : bi + batch_sz]
    r1_prompts = [build_round1_prompt(tok, s["statement"]) for s in chunk]
    sp1 = SamplingParams(n=n_r1, temperature=cur_temp, top_p=0.95, max_tokens=4608, seed=pass_idx * 10000 + bi + WORKER_ID)
    r1_outs = llm.generate(r1_prompts, sp1, use_tqdm=False)
    r1_verify_in = []
    r1_meta = []
    for s_idx, (s, ro) in enumerate(zip(chunk, r1_outs)):
     for c_idx, o in enumerate(ro.outputs):
      th, pf = extract_think_and_tactics(o.text, s["statement"])
      if pf and len(th) >= 25:
       r1_verify_in.append((s["statement"], pf, True))
       r1_meta.append((s_idx, c_idx, th, pf))
    r1_cks = verify_batch(r1_verify_in) if r1_verify_in else []
    by_prob_ok: dict[int, list[tuple[str, str, dict]]] = {i: [] for i in range(len(chunk))}
    by_prob_fail: dict[int, list[tuple[str, str, dict]]] = {i: [] for i in range(len(chunk))}
    for (s_idx, c_idx, th, pf), ck in zip(r1_meta, r1_cks):
     st = ck.get("status")
     if st == "proved" and not proof_problem(pf, allow_sorry=False):
      by_prob_ok[s_idx].append((th, pf, ck))
     elif st in ("error", "incomplete"):
      by_prob_fail[s_idx].append((th, pf, ck))
    repair_queue = []
    for s_idx, s in enumerate(chunk):
     stats["problems_processed"] += 1
     oks = sorted(by_prob_ok[s_idx], key=lambda x: len(x[0]) + len(x[1]))
     fails = by_prob_fail[s_idx]
     if oks:
      stats["problems_solved"] += 1
      if 0 < len(oks) < max(2, n_r1 - 1) and s["priority"] in (1, 2):
       fhard.write(json.dumps({"id": s["id"], "source": s["source"], "statement": s["statement"], "statement_zh": s.get("statement_zh", ""), "r1_solved": len(oks), "r1_total": n_r1}, ensure_ascii=False) + "\n")
      seen_pf = set()
      kept = 0
      for th, pf, ck in oks:
       h = hashlib.md5(pf.encode("utf-8")).hexdigest()
       if h in seen_pf:
        continue
       seen_pf.add(h)
       rec = make_sft_record(
        f"w{WORKER_ID}_p{pass_idx}_dir_{s['id']}_{kept}",
        f"{s['source']}_teacher_direct",
        s["statement"],
        s.get("statement_zh", ""),
        [(th, pf, ck)],
        skip_submit=(RNG.random() < 0.75),
       )
       fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
       stats["direct_trajs"] += 1
       kept += 1
       if kept >= (2 if s["priority"] in (1, 2) else 1):
        break
      if fails and s["priority"] in (1, 2):
       repair_queue.append((s_idx, s, [fails[0]]))
     else:
      uniq_f = []
      seen_f = set()
      for th, pf, ck in fails:
       if pf not in seen_f:
        seen_f.add(pf)
        uniq_f.append((th, pf, ck))
       if len(uniq_f) >= 2:
        break
      for uf in uniq_f:
       repair_queue.append((s_idx, s, [uf]))
    for r_turn in (2, 3):
     if not repair_queue or time_left() <= 900:
      break
     rep_prompts = [build_repair_prompt(tok, s["statement"], hist[-1][1], hist[-1][2]) for (_, s, hist) in repair_queue]
     sp_rep = SamplingParams(n=2, temperature=cur_temp, top_p=0.95, max_tokens=4608, seed=pass_idx * 20000 + bi * 10 + r_turn)
     rep_outs = llm.generate(rep_prompts, sp_rep, use_tqdm=False)
     rep_verify_in = []
     rep_meta = []
     for q_idx, ((s_idx, s, hist), ro) in enumerate(zip(repair_queue, rep_outs)):
      prev_pf = hist[-1][1].strip()
      for o_idx, o in enumerate(ro.outputs):
       th2, pf2 = extract_think_and_tactics(o.text, s["statement"])
       if pf2 and pf2.strip() != prev_pf and len(th2) >= 20:
        rep_verify_in.append((s["statement"], pf2, True))
        rep_meta.append((q_idx, o_idx, th2, pf2))
     rep_cks = verify_batch(rep_verify_in) if rep_verify_in else []
     solved_q = set()
     next_fail_by_q: dict[int, tuple[str, str, dict]] = {}
     for (q_idx, o_idx, th2, pf2), ck2 in zip(rep_meta, rep_cks):
      if q_idx in solved_q:
       continue
      s_idx, s, hist = repair_queue[q_idx]
      st2 = ck2.get("status")
      if st2 == "proved" and not proof_problem(pf2, allow_sorry=False):
       solved_q.add(q_idx)
       if not by_prob_ok[s_idx]:
        stats["problems_solved"] += 1
        by_prob_ok[s_idx].append((th2, pf2, ck2))
        if s["priority"] in (1, 2):
         fhard.write(json.dumps({"id": s["id"], "source": s["source"], "statement": s["statement"], "statement_zh": s.get("statement_zh", ""), "solved_on_turn": r_turn}, ensure_ascii=False) + "\n")
       full_turns = list(hist) + [(th2, pf2, ck2)]
       rec = make_sft_record(
        f"w{WORKER_ID}_p{pass_idx}_rep{r_turn}_{s['id']}_{q_idx}",
        f"{s['source']}_teacher_repair_t{r_turn}",
        s["statement"],
        s.get("statement_zh", ""),
        full_turns,
        skip_submit=(RNG.random() < 0.70),
       )
       fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
       stats["multiturn_repair_trajs"] += 1
      elif st2 in ("error", "incomplete") and q_idx not in next_fail_by_q and s["priority"] in (1, 2):
       next_fail_by_q[q_idx] = (th2, pf2, ck2)
     next_queue = []
     if r_turn == 2:
      for q_idx, nxt in next_fail_by_q.items():
       if q_idx not in solved_q:
        s_idx, s, hist = repair_queue[q_idx]
        next_queue.append((s_idx, s, list(hist) + [nxt]))
     repair_queue = next_queue
    fout.flush()
    fhard.flush()
    save_stats()
    wlog(
     f"Pass#{pass_idx} [{min(bi+batch_sz, len(work_queue))}/{len(work_queue)}] "
     f"solved={stats['problems_solved']} direct={stats['direct_trajs']} "
     f"repair={stats['multiturn_repair_trajs']} guided={stats['guided_subgoal_trajs']} "
     f"repl_cks={stats['repl_checks']}"
    )
 finally:
  fout.close()
  fhard.close()
  save_stats()
  pool.close()
 wlog("Worker finished cleanly!")
 return 0
if __name__ == "__main__":
 raise SystemExit(main())
