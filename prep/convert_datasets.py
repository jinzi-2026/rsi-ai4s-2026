"""Build local proxy datasets for the AI4S math track (lean_prover).

No platform credentials are needed: reads public datasets that were already
downloaded by the agnes-rsi experiments and writes them in the schema expected
by the official rsijudge `lean_prover` plugin.

Usage:
    D:\\miniconda3\\python.exe convert_datasets.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"

MINIF2F_TEST = Path(r"D:\agnes-rsi-report\lean-harness\audit_results\minif2f_test.jsonl")
MINIF2F_VALID = Path(r"D:\agnes-rsi-report\lean-harness\audit_results\minif2f_valid.jsonl")
GOEDEL_SFT = Path(r"D:\agnes-rsi-report\lean-harness\data\sft_goedel.jsonl")

SUFFIX = re.compile(r":=\s*(?:by\s+)?(?:sorry)?\s*$", re.IGNORECASE | re.DOTALL)
BY_ONLY = re.compile(r":=\s*by\s*$", re.IGNORECASE | re.DOTALL)


def normalize_statement(s: str) -> str | None:
    """Return a theorem statement ending in `:= by sorry`, or None."""
    s = (s or "").strip()
    if not s or s.startswith("--") or s.startswith("/-"):
        return None
    if not re.search(r"\b(?:theorem|lemma)\b", s):
        return None
    if BY_ONLY.search(s):
        s = BY_ONLY.sub(":= by sorry", s)
    elif SUFFIX.search(s):
        s = SUFFIX.sub(":= by sorry", s)
    else:
        return None
    return s.strip()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def body_key(statement: str) -> str:
    """Normalize a statement for leakage comparison, ignoring theorem name."""
    import hashlib
    s = re.sub(r"\s+", " ", statement.strip())
    s = re.sub(r"\b(theorem|lemma)\s+[^\s(:{\[]+", r"\1 NAME", s)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_minif2f(src: Path, name: str, limit: int | None = None) -> int:
    rows: list[dict] = []
    skipped = 0
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        stmt = normalize_statement(r.get("formal_statement") or "")
        if stmt is None:
            skipped += 1
            continue
        rows.append({
            "id": str(r.get("id") or r.get("name")),
            "statement": stmt,
            "statement_zh": r.get("informal_stmt") or "",
        })
        if limit and len(rows) >= limit:
            break
    out = OUT / name / "train.jsonl"
    write_jsonl(out, rows)
    write_jsonl(OUT / name / "eval.jsonl", rows)
    (OUT / name / "VERSION").write_text("local-proxy\n", encoding="utf-8")
    print(f"{name}: kept={len(rows)} skipped={skipped} -> {out}")
    return len(rows)


def build_goedel(exclude_keys: set[str]) -> int:
    rows: list[dict] = []
    skipped = 0
    removed: list[dict] = []
    seen: set[str] = set()
    for line in GOEDEL_SFT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        stmt = normalize_statement(r.get("statement") or "")
        proof = (r.get("proof") or "").strip()
        if stmt is None or not proof:
            skipped += 1
            continue
        key = stmt + "\n" + proof
        if key in seen:
            skipped += 1
            continue
        seen.add(key)
        if body_key(stmt) in exclude_keys:
            removed.append({"statement": stmt[:200], "proof_head": proof[:100]})
            continue
        rows.append({
            "id": f"goedel_{len(rows):05d}",
            "statement": stmt,
            "statement_zh": "",
            "reference_proof": proof,
            "header": r.get("prompt") or "",
        })
    out = OUT / "goedel_sft" / "train.jsonl"
    write_jsonl(out, rows)
    write_jsonl(OUT / "goedel_sft" / "eval.jsonl", rows)
    (OUT / "goedel_sft" / "VERSION").write_text("local-proxy\n", encoding="utf-8")
    (OUT / "goedel_sft" / "removed_minif2f_overlaps.json").write_text(
        json.dumps(removed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"goedel_sft: kept={len(rows)} skipped={skipped} removed_minif2f_overlaps={len(removed)} -> {out}")
    return len(rows)


def main() -> None:
    n_test = build_minif2f(MINIF2F_TEST, "minif2f_test")
    n_valid = build_minif2f(MINIF2F_VALID, "minif2f_valid")
    exclude: set[str] = set()
    for name in ("minif2f_test", "minif2f_valid"):
        for line in (OUT / name / "train.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                exclude.add(body_key(json.loads(line)["statement"]))
    n_goedel = build_goedel(exclude)
    print(f"total: minif2f_test={n_test}, minif2f_valid={n_valid}, goedel={n_goedel}")


if __name__ == "__main__":
    main()
