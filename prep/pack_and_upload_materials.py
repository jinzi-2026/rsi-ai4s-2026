"""Validate trajectories.jsonl (expected=800), build compliant materials.zip,
verify size/schema/no-secrets, and optionally upload via rsijudge.

Usage:
  D:\\miniconda3\\python.exe -u -X utf8 pack_and_upload_materials.py `
      --round-dir "D:\\vibe math\\rsi-ai4s-2026\\handoff\\ai4s-kit\\outputs\\lean_prover\\<round_id>" `
      --model-id "trio://.../sampler_weights/lean-prover-sft-v2" `
      --swanlab "https://swanlab.cn/@xingyuan/rsi-ai4s-2026-lean/runs/..." `
      --training-data "官方 train.jsonl 303 题（重复 2 次 = 606 条）+ 公开 Goedel-Workbook-Proofs 清洗去重子集 600 条（共 1,206 条 OpenAI function-calling 轨迹），未使用任何外部模型对测试题采样或蒸馏，未使用 test.jsonl。" `
      [--upload] [--note "Baseline LoRA SFT v2 on Qwen3.5-4B:peft:256k"]
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

from rsijudge.platform import check_materials_meta
from rsijudge.trajectory import validate_trajectories

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE / "agent_v1"
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|trio_[A-Za-z0-9_-]{16,}|PYTRIO_API_KEY\s*=\s*['\"][^'\"]+['\"])")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--swanlab", action="append", required=True, help="SwanLab run URL(s); first one is passed to --swanlab on upload")
    ap.add_argument("--training-data", required=True)
    ap.add_argument("--expected", type=int, default=800)
    ap.add_argument("--note", default=None)
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    round_dir = Path(args.round_dir).resolve()
    round_id = round_dir.name
    traj_path = round_dir / "trajectories.jsonl"
    if not traj_path.is_file():
        raise FileNotFoundError(f"Missing trajectories.jsonl: {traj_path}")

    # 1. Official rsijudge validate
    errs = validate_trajectories(traj_path, expected=args.expected)
    if errs:
        for e in errs[:20]:
            print("VALIDATE ERROR:", e)
        raise RuntimeError(f"validate_trajectories failed with {len(errs)} error(s)")

    # 2. Verify model_id in trajectories matches declared --model-id
    models_in_traj = set()
    submitted_non_empty = 0
    for ln in traj_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        models_in_traj.add(rec.get("model_id"))
        if rec.get("submission") and rec["submission"].get("proof"):
            submitted_non_empty += 1
    if models_in_traj != {args.model_id}:
        raise RuntimeError(f"Trajectory model_id mismatch: {models_in_traj} != {{ {args.model_id!r} }}")

    primary_swanlab, note = check_materials_meta(args.swanlab[0], args.note)
    materials_meta = {
        "model_id": args.model_id,
        "swanlab": args.swanlab,
        "training_data": args.training_data,
    }

    # 3. Scan agent_v1 files for accidental secrets
    agent_files = [p for p in sorted(AGENT_DIR.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
    for p in agent_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        if SECRET_RE.search(txt):
            raise RuntimeError(f"Potential secret detected in {p} — aborting!")

    # 4. Pack materials.zip
    zip_path = round_dir / "materials.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(traj_path, arcname="trajectories.jsonl")
        zf.writestr("materials.json", json.dumps(materials_meta, ensure_ascii=False, indent=2))
        for p in agent_files:
            rel = p.relative_to(AGENT_DIR).as_posix()
            zf.write(p, arcname=f"agent/{rel}")
        folded_path = round_dir / "folded_requests.jsonl"
        if folded_path.is_file():
            zf.write(folded_path, arcname="agent/folded_requests.jsonl")

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    if size_mb > 195.0:
        raise RuntimeError(f"materials.zip exceeds 200 MB limit: {size_mb:.2f} MB")

    print(
        json.dumps(
            {
                "round_id": round_id,
                "zip_path": str(zip_path),
                "zip_size_mb": round(size_mb, 3),
                "trajectories_validated": args.expected,
                "non_empty_proof_submissions": submitted_non_empty,
                "model_id": args.model_id,
                "primary_swanlab": primary_swanlab,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.upload:
        from rsijudge.cli import _client
        resp = _client().upload_materials("lean_prover", round_id, zip_path.read_bytes(), swanlab=primary_swanlab, note=note)
        print("UPLOAD RESPONSE:", json.dumps(resp, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
