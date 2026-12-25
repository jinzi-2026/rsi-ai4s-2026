"""Build zero-leakage v5 distillation seed resource package + 50-task held-out validation suite.

Strict compliance with GEMINI.md & contest rules:
  1. NEVER reads, touches, or includes `test.jsonl` or `minif2f_test`.
  2. Freezes a 50-task local held-out benchmark `prep/data/bench_eval50/train.jsonl`:
       - All 10 held-out official train tasks from `prep/data/bench_train10/train.jsonl`
       - 40 held-out `minif2f_valid` tasks (all 12 from `bench_minif2f_val12` + 28 stratified tasks)
     and asserts ZERO ID or normalized-statement overlap with `distill_seeds_v5.jsonl.gz`.
  3. Packages `prep/v5_seed_pkg/` (< 1 MB total) for `tickey put` + `tickey res upload`:
       - `distill_seeds_v5.jsonl.gz` (293 official_train + 191 minif2f_valid + 1,800 stratified Goedel)
       - `system.md` & `tools.json`
       - `exact_repl_verifier.py` (standalone copy of official `rsijudge.topics.lean_prover` lexical
         `proof_problem`, `Spliced`, `#print axioms`, and `ReplPool` with zero external package deps)
       - `manifest.json` (counts & SHA-256 digests)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT_DATA = HERE.parent / "handoff" / "ai4s-kit" / "data" / "lean_prover"
PKG_DIR = HERE / "v5_seed_pkg"
EVAL50_DIR = HERE / "data" / "bench_eval50"


def norm_sig(stmt: str) -> str:
    s = re.sub(r"/-.*?-/", " ", stmt or "", flags=re.S)
    s = re.sub(r"--[^\n]*", " ", s)
    head = s.split(":=", 1)[0]
    # Drop theorem/lemma name so even renamed duplicates are caught!
    head = re.sub(r"^\s*(?:theorem|lemma)\s+[^\s(:{\[]+", "", head.strip())
    return re.sub(r"\s+", " ", head).strip()


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


EXACT_REPL_VERIFIER_CODE = '''"""Exact standalone port of rsijudge.topics.lean_prover (v0.2.2) _lean_check + ReplPool.

Uses `tokens.py` copied verbatim from `rsijudge.topics.lean_prover.tokens` so every single
lexical check (`proof_problem`, `_REJECT_CHARS`, `_char_literal_at`, `_FORBIDDEN_TOKENS`,
`FINAL_FORBIDDEN`, `CHECK_FORBIDDEN`, `Spliced` relative line/col mapping, `HEADER`, and
`#print axioms` against `ALLOWED_AXIOMS`) matches the official contest judge 100%.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from tokens import COMMAND_TOKENS, HASH_TOKENS, QUOTE_TOKENS

HEADER = "import Mathlib\\nset_option maxHeartbeats 400000\\nopen Real Nat Finset BigOperators\\n"
ALLOWED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")

_WORDS = ["admit", "native_decide", "axiom", "unsafe", "implemented_by", "extern", "opaque", "run_tac", "elab", "macro", "syntax"]
_SYMBOLS = [r"#eval\\b", r"\\bdecide!"]


def _forbidden(words: List[str], symbols: List[str]) -> "re.Pattern[str]":
    return re.compile("|".join([r"\\b(?:" + "|".join(words) + r")\\b"] + symbols))


FINAL_FORBIDDEN = _forbidden(["sorry"] + _WORDS, _SYMBOLS)
CHECK_FORBIDDEN = _forbidden(_WORDS, _SYMBOLS)

_ALLOWED_COMMAND_TOKENS = {"$", "?", "open", "set_option"}
_EXEC_TOKENS = {
    "run_tac", "by_elab", "eval%", "show_term_elab", "elabToSyntax%",
    "native_decide", "bv_decide", "bv_decide?", "polyrith", "sudo", "unsafe", "decide!",
}
_FORBIDDEN_TOKENS = sorted((COMMAND_TOKENS - _ALLOWED_COMMAND_TOKENS) | HASH_TOKENS | _EXEC_TOKENS, key=lambda t: (-len(t), t))
_QUOTE_TOKENS = sorted(QUOTE_TOKENS, key=lambda t: (-len(t), t))
_REJECT_CHARS = (
    (\'"\', \'字符串（"）\'),
    ("`", "反引号（`）"),
    ("«", "«»"),
    ("»", "«»"),
    ("/--", "文档注释（/--）"),
    ("/-!", "文档注释（/-!）"),
)


def _letter_like(o: int) -> bool:
    return (
        (0x3B1 <= o <= 0x3C9 and o != 0x3BB)
        or (0x391 <= o <= 0x3A9 and o not in (0x3A0, 0x3A3))
        or 0x3CA <= o <= 0x3FB
        or 0x1F00 <= o <= 0x1FFE
        or 0x2100 <= o <= 0x214F
        or 0x1D49C <= o <= 0x1D59F
    )


def _id_first(c: str) -> bool:
    return (c.isascii() and (c.isalpha() or c == "_")) or _letter_like(ord(c))


def _id_rest(c: str) -> bool:
    o = ord(c)
    return (
        (c.isascii() and (c.isalnum() or c in "_'!?"))
        or _letter_like(o)
        or 0x2080 <= o <= 0x2089
        or 0x2090 <= o <= 0x209C
        or 0x1D62 <= o <= 0x1D6A
    )


def strip_comments(text: str) -> Optional[str]:
    out: List[str] = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("--", i):
            j = text.find("\\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif text.startswith("/-", i):
            depth, i = 1, i + 2
            while depth:
                a, b = text.find("/-", i), text.find("-/", i)
                if b < 0:
                    return None
                if 0 <= a < b:
                    depth, i = depth + 1, a + 2
                else:
                    depth, i = depth - 1, b + 2
            out.append(" ")
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _char_literal_at(code: str) -> Optional[int]:
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c.isspace():
            i += 1
        elif _id_first(c):
            i += 1
            while i < n and _id_rest(code[i]):
                i += 1
        elif c.isascii() and c.isdigit():
            i += 1
            while i < n and code[i].isascii() and (code[i].isalnum() or code[i] in "._"):
                i += 1
        else:
            tk = next((t for t in _QUOTE_TOKENS if code.startswith(t, i)), None)
            if tk:
                i += len(tk)
            elif c == "'":
                return i
            else:
                i += 1
    return None


def _token_at(code: str) -> Optional[str]:
    for tk in _FORBIDDEN_TOKENS:
        start = 0
        while True:
            i = code.find(tk, start)
            if i < 0:
                break
            start = i + 1
            if _id_first(tk[0]):
                if i > 0 and _id_rest(code[i - 1]):
                    continue
                end = i + len(tk)
                if _id_rest(tk[-1]) and end < len(code) and _id_rest(code[end]):
                    continue
            return tk
    return None


def proof_problem(proof: str, allow_sorry: bool = False) -> Optional[str]:
    if not proof or not proof.strip():
        return "证明不能为空"
    if len(proof) > 20000:
        return "证明超过 20000 字符上限"
    for bad, what in _REJECT_CHARS:
        if bad in proof:
            return f"证明中不能出现{what}"
    code = strip_comments(proof)
    if code is None:
        return "证明中的块注释没有结束（/- 缺少对应的 -/）"
    if _char_literal_at(code) is not None:
        return "证明中不能出现字符字面量（'x'）"
    tk = _token_at(code)
    if tk:
        return f"证明中出现了禁止的关键字：{tk}"
    bad = (CHECK_FORBIDDEN if allow_sorry else FINAL_FORBIDDEN).search(code)
    if bad:
        return f"证明中出现了禁止的关键字：{bad.group(0)}"
    return None


_STATEMENT_END = re.compile(r":=\\s*(?:by\\s+)?sorry\\s*$")
_LEADING = re.compile(r"\\s*(?:by(?![\\w'.!?])\\s*)?")


def theorem_name(statement: str) -> Optional[str]:
    names = re.findall(r"\\b(?:theorem|lemma)\\s+([^\\s(:{\\[]+)", statement)
    return names[-1] if names else None


class Spliced:
    def __init__(self, statement: str, proof: str):
        body = _STATEMENT_END.sub("", statement.strip()).rstrip()
        text = proof.rstrip()
        removed = _LEADING.match(text).group(0)
        rest = text[len(removed):]
        self.lines_removed = removed.count("\\n")
        self.first_col = len(removed) - (removed.rfind("\\n") + 1)
        self.proof_line = body.count("\\n") + 2
        self.source = body + " := by\\n" + "\\n".join("  " + ln for ln in rest.splitlines()) + "\\n"

    def to_proof(self, line: int, column: int) -> Tuple[int, int]:
        rel = line - self.proof_line
        if rel < 0:
            return 0, 0
        col = max(0, column - 2) + (self.first_col if rel == 0 else 0)
        return rel + 1 + self.lines_removed, col


def parse_axioms(text: str) -> Optional[List[str]]:
    if "does not depend on any axioms" in text:
        return []
    m = re.search(r"depends on axioms:\\s*\\[([^\\]]*)\\]", text)
    if not m:
        return None
    return sorted({a.strip() for a in m.group(1).split(",") if a.strip()})


def bad_axioms(axioms: List[str]) -> List[str]:
    return [a for a in axioms if a not in ALLOWED_AXIOMS]


def messages_from(out: Dict, spliced: Optional[Spliced], max_messages: int = 50, max_chars: int = 4000) -> List[Dict]:
    result = []
    for m in out.get("messages", [])[:max_messages]:
        line, col = m.get("pos", {}).get("line", 0), m.get("pos", {}).get("column", 0)
        if spliced is not None:
            line, col = spliced.to_proof(line, col)
        result.append({"severity": m.get("severity", "error"), "line": line, "column": col, "text": str(m.get("data", ""))[:max_chars]})
    return result


def goals_from(out: Dict, spliced: Spliced, max_goals: int = 50, max_chars: int = 4000) -> List[Dict]:
    result = []
    for s in out.get("sorries", [])[:max_goals]:
        line, col = spliced.to_proof(s.get("pos", {}).get("line", 0), s.get("pos", {}).get("column", 0))
        result.append({"line": line, "column": col, "goal": str(s.get("goal", ""))[:max_chars]})
    return result


def kill_group(proc: "subprocess.Popen") -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


class ReplTimeout(Exception):
    pass


class ReplDied(Exception):
    pass


class ExactRepl:
    def __init__(self, lake: str, repl_bin: str, workspace: Path, timeout: float = 45.0, restart_every: int = 160, env_extra: Optional[Dict[str, str]] = None):
        self.lake = lake
        self.repl_bin = repl_bin
        self.workspace = Path(workspace)
        self.timeout = timeout
        self.restart_every = restart_every
        self.env_extra = env_extra or {}
        self.proc: Optional[subprocess.Popen] = None
        self.count = 0

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        self.close()
        env = dict(os.environ, **self.env_extra)
        self.proc = subprocess.Popen(
            [self.lake, "env", self.repl_bin],
            cwd=str(self.workspace),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=(sys.platform != "win32"),
        )
        try:
            out = self._send({"cmd": HEADER.strip()}, 300.0)
        except (ReplTimeout, ReplDied) as e:
            self.close()
            raise RuntimeError(f"Lean REPL failed to start: {type(e).__name__}") from None
        errors = [m for m in out.get("messages", []) if m.get("severity") == "error"]
        if out.get("env") != 0 or errors:
            self.close()
            raise RuntimeError(f"Lean REPL failed loading Mathlib: {(errors or [out])[0]}")
        self.count = 0

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            kill_group(self.proc)
        self.proc = None

    def _send(self, obj: Dict, timeout: float) -> Dict:
        proc = self.proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\\n\\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise ReplDied from None
        result: Dict[str, Any] = {}

        def reader() -> None:
            buf = ""
            while True:
                line = proc.stdout.readline()
                if not line:
                    result["died"] = True
                    return
                if not line.strip() and buf.strip():
                    try:
                        result["out"] = json.loads(buf)
                    except ValueError:
                        result["died"] = True
                    return
                buf += line

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            kill_group(proc)
            raise ReplTimeout
        if result.get("died"):
            kill_group(proc)
            raise ReplDied
        return result["out"]

    def run(self, cmd: str, env: int = 0) -> Dict:
        if not self.alive or self.count >= self.restart_every:
            self.start()
        self.count += 1
        try:
            return self._send({"cmd": cmd, "env": env}, self.timeout)
        except ReplTimeout:
            self.proc = None
            return {"_status": "TIMEOUT"}
        except ReplDied:
            self.proc = None
            return {"_status": "MEMORY"}


class ExactReplPool:
    def __init__(self, lake: str, repl_bin: str, workspace: Path, size: int = 4, timeout: float = 45.0, env_extra: Optional[Dict[str, str]] = None):
        self.lake = lake
        self.repl_bin = repl_bin
        self.workspace = Path(workspace)
        self.size = max(1, size)
        self.timeout = timeout
        self.env_extra = env_extra or {}
        self.free: "queue.Queue[ExactRepl]" = queue.Queue()
        self.repls: List[ExactRepl] = []
        self.lock = threading.Lock()
        atexit.register(self.close)

    @contextlib.contextmanager
    def acquire(self) -> Iterator[ExactRepl]:
        try:
            repl = self.free.get_nowait()
        except queue.Empty:
            with self.lock:
                if len(self.repls) < self.size:
                    repl = ExactRepl(self.lake, self.repl_bin, self.workspace, timeout=self.timeout, env_extra=self.env_extra)
                    self.repls.append(repl)
                else:
                    repl = None
            if repl is None:
                repl = self.free.get()
        try:
            yield repl
        finally:
            self.free.put(repl)

    def lean_check(self, statement: str, proof: str, allow_sorry: bool = True) -> Dict[str, Any]:
        prob = proof_problem(proof, allow_sorry=allow_sorry)
        if prob:
            return {"status": "error", "goals": [], "messages": [{"severity": "error", "line": 0, "column": 0, "text": prob}]}
        spliced = Spliced(statement, proof)
        with self.acquire() as repl:
            out = repl.run(spliced.source, env=0)
            st = out.get("_status")
            if st == "TIMEOUT":
                return {"status": "error", "goals": [], "messages": [{"severity": "error", "line": 0, "column": 0, "text": f"TIMEOUT: Lean 运行超过 {self.timeout:.0f} 秒，已中止。"}]}
            if st == "MEMORY":
                return {"status": "error", "goals": [], "messages": [{"severity": "error", "line": 0, "column": 0, "text": "MEMORY: Lean 进程异常退出或超出内存上限。"}]}
            if "message" in out and "messages" not in out:
                return {"status": "error", "goals": [], "messages": [{"severity": "error", "line": 0, "column": 0, "text": str(out["message"])[:4000]}]}
            messages = messages_from(out, spliced)
            goals = goals_from(out, spliced)
            if any(m["severity"] == "error" for m in messages):
                return {"status": "error", "messages": messages, "goals": goals}
            if goals or any("declaration uses \'sorry\'" in m["text"] or "declaration uses `sorry`" in m["text"] for m in messages):
                return {"status": "incomplete", "messages": messages, "goals": goals}
            tname = theorem_name(statement)
            if not tname:
                return {"status": "error", "messages": [{"severity": "error", "line": 0, "column": 0, "text": "找不到定理名"}], "goals": []}
            ax_out = repl.run(f"set_option pp.fullNames true in\\n#print axioms {tname}", env=out.get("env", 0))
            if ax_out.get("_status") in ("TIMEOUT", "MEMORY"):
                return {"status": "error", "messages": [{"severity": "error", "line": 0, "column": 0, "text": "读取公理超时"}], "goals": []}
        axioms = parse_axioms(" ".join(str(m.get("data", "")) for m in ax_out.get("messages", [])))
        if axioms is None:
            messages.append({"severity": "error", "line": 0, "column": 0, "text": "无法读取证明依赖的公理"})
            return {"status": "error", "messages": messages, "goals": []}
        bad_ax = bad_axioms(axioms)
        if bad_ax:
            messages.append({"severity": "error", "line": 0, "column": 0, "text": f"使用了不允许的公理：{\', \'.join(bad_ax)}"})
            return {"status": "error", "messages": messages, "goals": []}
        if not allow_sorry:
            prob_final = proof_problem(proof, allow_sorry=False)
            if prob_final:
                return {"status": "error", "goals": [], "messages": [{"severity": "error", "line": 0, "column": 0, "text": prob_final}]}
        return {"status": "proved", "messages": messages, "goals": [], "axioms": axioms}

    def close(self) -> None:
        with self.lock:
            repls, self.repls = list(self.repls), []
        for r in repls:
            r.close()
'''


def main() -> int:
    rng = random.Random(20261221)
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    EVAL50_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build frozen 50-task zero-leakage local validation benchmark (`bench_eval50`)
    train10 = load_jsonl(HERE / "data" / "bench_train10" / "train.jsonl")
    val12 = load_jsonl(HERE / "data" / "bench_minif2f_val12" / "train.jsonl")
    mf_valid_all = load_jsonl(HERE / "data" / "minif2f_valid" / "train.jsonl")

    val12_ids = {r["id"] for r in val12}
    mf_rest = [r for r in mf_valid_all if r["id"] not in val12_ids]
    rng.shuffle(mf_rest)
    val_extra28 = mf_rest[:28]

    eval50_rows = []
    for r in train10:
        eval50_rows.append({**r, "eval_split": "official_train10"})
    for r in val12 + val_extra28:
        eval50_rows.append({**r, "eval_split": "minif2f_val40"})
    assert len(eval50_rows) == 50, f"Expected 50 eval tasks, got {len(eval50_rows)}"

    (EVAL50_DIR / "VERSION").write_text("0.2.2\n", encoding="utf-8", newline="\n")
    with (EVAL50_DIR / "train.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in eval50_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    holdout_ids = {r["id"] for r in eval50_rows}
    holdout_sigs = {norm_sig(r["statement"]) for r in eval50_rows}

    # 2. Build zero-leakage distillation seeds (`distill_seeds_v5.jsonl.gz`)
    seeds: list[dict] = []
    seen_sigs: set[str] = set()

    # Tier 1: Official train.jsonl minus 10 holdout tasks (293 tasks)
    official_all = load_jsonl(KIT_DATA / "train.jsonl")
    tier1_cnt = 0
    for r in official_all:
        if r["id"] in holdout_ids or norm_sig(r["statement"]) in holdout_sigs:
            continue
        sig = norm_sig(r["statement"])
        seen_sigs.add(sig)
        seeds.append({
            "id": str(r["id"]),
            "source": "official_train",
            "priority": 1,
            "statement": r["statement"],
            "statement_zh": r.get("statement_zh", "") or "",
            "reference_proof": r.get("reference_proof", "") or "",
        })
        tier1_cnt += 1

    # Tier 2: Remaining miniF2F-valid tasks minus 40 holdout tasks (191 tasks)
    tier2_cnt = 0
    for r in mf_valid_all:
        sig = norm_sig(r["statement"])
        if r["id"] in holdout_ids or sig in holdout_sigs or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        seeds.append({
            "id": f"mfv_{r['id']}",
            "source": "minif2f_valid",
            "priority": 2,
            "statement": r["statement"],
            "statement_zh": r.get("statement_zh", "") or "",
            "reference_proof": "",
        })
        tier2_cnt += 1

    # Tier 3: Stratified competition-grade Goedel verified problems (1,800 tasks)
    # Mix medium (3-8 lines) and structured multi-have (9-35 lines) theorems so the model masters both!
    goedel_all = load_jsonl(HERE / "data" / "goedel_static_checked" / "verified.jsonl")
    rng.shuffle(goedel_all)
    g_struct, g_med = [], []
    for r in goedel_all:
        st = r.get("statement", "")
        pf = r.get("reference_proof", "") or ""
        sig = norm_sig(st)
        if not st or sig in holdout_sigs or sig in seen_sigs:
            continue
        n_lines = len([ln for ln in pf.splitlines() if ln.strip()])
        has_have = ("have " in pf)
        if 6 <= n_lines <= 36 and has_have and len(pf) <= 2200:
            g_struct.append(r)
        elif 2 <= n_lines <= 12 and len(pf) <= 1400:
            g_med.append(r)

    chosen_goedel = g_struct[:1200] + g_med[:600]
    rng.shuffle(chosen_goedel)
    tier3_cnt = 0
    for r in chosen_goedel:
        sig = norm_sig(r["statement"])
        if sig in holdout_sigs or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        seeds.append({
            "id": f"gdl_{r['id']}",
            "source": "goedel_curated",
            "priority": 3,
            "statement": r["statement"],
            "statement_zh": r.get("statement_zh", "") or "",
            "reference_proof": r.get("reference_proof", "") or "",
        })
        tier3_cnt += 1

    # Assert strict zero overlap with holdout!
    for s in seeds:
        assert s["id"] not in holdout_ids, f"Holdout ID leaked: {s['id']}"
        assert norm_sig(s["statement"]) not in holdout_sigs, f"Holdout sig leaked: {s['id']}"

    gz_path = PKG_DIR / "distill_seeds_v5.jsonl.gz"
    raw_bytes = ("\n".join(json.dumps(s, ensure_ascii=False) for s in seeds) + "\n").encode("utf-8")
    with gzip.open(gz_path, "wb", compresslevel=9) as gf:
        gf.write(raw_bytes)

    # 3. Copy tokens.py, system.md, tools.json, and write exact_repl_verifier.py
    import rsijudge.topics.lean_prover.tokens as _tok_mod
    shutil.copyfile(_tok_mod.__file__, PKG_DIR / "tokens.py")
    shutil.copyfile(HERE / "agent_v1" / "prompts" / "system.md", PKG_DIR / "system.md")
    shutil.copyfile(HERE / "data" / "sft_mix_v1" / "tools.json", PKG_DIR / "tools.json")
    (PKG_DIR / "exact_repl_verifier.py").write_text(EXACT_REPL_VERIFIER_CODE, encoding="utf-8", newline="\n")

    files_meta = {}
    for p in sorted(PKG_DIR.glob("*")):
        if p.is_file() and p.name != "manifest.json":
            files_meta[p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    manifest = {
        "eval50_holdout_count": len(eval50_rows),
        "total_seeds": len(seeds),
        "tier1_official_train": tier1_cnt,
        "tier2_minif2f_valid": tier2_cnt,
        "tier3_goedel_curated": tier3_cnt,
        "zero_holdout_overlap_verified": True,
        "zero_test_touched": True,
        "files": files_meta,
    }
    (PKG_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
