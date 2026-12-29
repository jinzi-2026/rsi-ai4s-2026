"""Validate trajectories.jsonl (expected=800), build compliant materials.zip,
verify size/schema/no-secrets, and optionally upload via rsijudge.

Example (PowerShell, local packaging only)
  python -u -X utf8 pack_and_upload_materials.py `
      --agent v11 --round-dir "outputs/lean_prover/<round_id>" `
      --model-id "<actual sampler URI>" --swanlab "<actual run URL>" `
      --training-data "<describe the actual training data>"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

from rsijudge.platform import check_materials_meta
from check_round import audit, records, verify_v12_inputs

HERE = Path(__file__).resolve().parent
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|trio_[A-Za-z0-9_-]{16,}|PYTRIO_API_KEY\s*=\s*['\"][^'\"]+['\"])")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-dir", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--swanlab", action="append", required=True, help="SwanLab run URL(s); first one is passed to --swanlab on upload")
    ap.add_argument("--training-data", required=True)
    ap.add_argument("--expected", type=int, choices=[800], default=800)
    ap.add_argument("--agent", choices=["v1", "v11", "v12"], required=True, help="Agent actually used in this round")
    ap.add_argument("--note", default=None)
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    round_dir = Path(args.round_dir).resolve()
    round_id = round_dir.name
    traj_path = round_dir / "trajectories.jsonl"
    if not traj_path.is_file():
        raise FileNotFoundError(f"Missing trajectories.jsonl: {traj_path}")

    report = audit(round_dir)
    if not report["ok"]:
        raise RuntimeError(f"Round incomplete or invalid: {report}")
    agent_dir = HERE / f"agent_{args.agent}"
    config_path = round_dir / "inference.json"
    config = None
    if args.agent in ("v11", "v12"):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["agent"]["version"] != args.agent:
            raise RuntimeError("Agent version mismatch")
        if args.agent == "v12":
            from agent_v12.run import fingerprint
            digest = fingerprint()
            verify_v12_inputs(round_dir)
        else:
            digest = hashlib.sha256((agent_dir / "run.py").read_bytes()
                                    + (agent_dir / "prompts/system.md").read_text(encoding="utf8").encode()).hexdigest()
        if config.get("code_and_prompt_sha256") != digest or config["model_id"] != args.model_id:
            raise RuntimeError("Agent, prompt or model changed since evaluation")
    elif config_path.exists():
        raise RuntimeError("This directory contains a versioned inference config")

    models_in_traj = set()
    submitted_non_empty = 0
    for rec in records(traj_path):
        meta = rec.get("meta") or {}
        if config is not None and any(meta.get(k) != config[k] for k in ("model_id", "sampling", "agent")):
            raise RuntimeError("Trajectory and inference config disagree")
        if config is None and (meta.get("agent") or {}).get("version") in ("v11", "v12"):
            raise RuntimeError("Specify the agent version declared in the trajectories")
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

    # Include only source code and static prompts.
    agent_files = {p.relative_to(agent_dir).as_posix(): p for p in sorted(agent_dir.rglob("*"))
                   if p.is_file() and p.suffix in {".py", ".md"}}
    if args.agent == "v12":
        for name in ("run.py", "prompts/system.md"):
            agent_files["agent_v11/" + name] = HERE / "agent_v11" / name
    for p in agent_files.values():
        txt = p.read_text(encoding="utf-8", errors="replace")
        if SECRET_RE.search(txt):
            raise RuntimeError(f"Potential secret detected in {p} — aborting!")

    # 4. Pack materials.zip
    zip_path = round_dir / f"materials-{args.agent}.zip"
    with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(traj_path, arcname="trajectories.jsonl")
        zf.writestr("materials.json", json.dumps(materials_meta, ensure_ascii=False, indent=2))
        for rel, p in agent_files.items():
            zf.write(p, arcname=f"agent/{rel}")
        if config is not None:
            zf.write(config_path, arcname="agent/inference.json")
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
