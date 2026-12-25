"""Persistent GPU + 4-Direct-REPL Worker Daemon (`cuda:1..3`) for 4xA100 Wave-Batched Rollouts & Eval (v7.0)."""

from __future__ import annotations

import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import torch

PKG_DIR = os.environ["PKG_DIR"]
sys.path.insert(0, PKG_DIR)

from exact_repl_verifier import ExactReplPool  # noqa: E402
from qwen35_core import load_lora_into, load_qwen35_text_lora, rollout_problems_wave_batched  # noqa: E402


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    wid = int(sys.argv[1])
    ipc_dir = Path(os.environ["IPC_DIR"])
    model_dir = Path(os.environ["MODEL_PATH_FILE"]).read_text(encoding="utf-8").strip()
    init_adapter_dir = os.environ.get("INIT_ADAPTER_DIR", "").strip() or None
    rank = int(os.environ.get("LORA_RANK", "24"))

    device = "cuda:0"
    seed = 42 + wid * 1009
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tc_dir = os.environ["LEAN_TOOLCHAIN_DIR"]
    extra = {
        "LEAN_SYSROOT": tc_dir,
        "LD_LIBRARY_PATH": os.path.join(tc_dir, "lib", "lean") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
        "PATH": os.path.join(tc_dir, "bin") + ":" + os.environ.get("PATH", ""),
    }
    repl_pool = ExactReplPool(
        lake="DIRECT",
        repl_bin=os.environ["REPL_BIN"],
        workspace=os.environ["MATHLIB_WS"],
        size=4,
        timeout=45.0,
        env_extra=extra,
    )
    warm = repl_pool.lean_check("theorem w_warm : (1 : ℕ) + 1 = 2 := by sorry", "norm_num", allow_sorry=False)
    assert warm.get("status") == "proved", f"[W{wid}] REPL warmup failed: {warm}"

    peft_model, tokenizer = load_qwen35_text_lora(model_dir, device=device, rank=rank, init_adapter_dir=init_adapter_dir)
    system_prompt = (Path(PKG_DIR) / "system.md").read_text(encoding="utf-8").strip()
    tools_all = json.loads((Path(PKG_DIR) / "tools.json").read_text(encoding="utf-8"))

    ready_path = ipc_dir / f"ready_w{wid}.json"
    task_path = ipc_dir / f"task_w{wid}.json"
    done_path = ipc_dir / f"done_w{wid}.json"
    write_json_atomic(ready_path, {"wid": wid, "pid": os.getpid(), "ts": time.time()})
    print(f"[W{wid}] Ready: Qwen3.5-4B LoRA r={rank} (warm={bool(init_adapter_dir)}) + 4-Direct-REPL warm!", flush=True)

    last_task_id = ""
    try:
        while True:
            if not task_path.is_file():
                time.sleep(0.25)
                continue
            try:
                cmd = json.loads(task_path.read_text(encoding="utf-8"))
            except Exception:
                time.sleep(0.1)
                continue
            tid = str(cmd.get("task_id", ""))
            if not tid or tid == last_task_id:
                time.sleep(0.25)
                continue
            last_task_id = tid

            if cmd.get("action") == "shutdown":
                write_json_atomic(done_path, {"task_id": tid, "ok": True})
                break

            t0 = time.time()
            try:
                lora_pt = cmd.get("lora_path", "")
                if lora_pt and os.path.isfile(lora_pt):
                    load_lora_into(peft_model, lora_pt, device=device)

                outputs = rollout_problems_wave_batched(
                    peft_model=peft_model,
                    tokenizer=tokenizer,
                    repl_pool=repl_pool,
                    system_prompt=system_prompt,
                    tools_all=tools_all,
                    problems=cmd.get("problems", []),
                    group_size=int(cmd.get("group_size", 2)),
                    max_turns=int(cmd.get("max_turns", 5)),
                    max_gen_tokens=int(cmd.get("max_gen_tokens", 4096)),
                    temperature=float(cmd.get("temperature", 0.6)),
                    device=device,
                    mode=str(cmd.get("mode", "eval")),
                    max_total_seq_len=int(cmd.get("max_total_seq_len", 11264)),
                    max_gpu_batch=int(cmd.get("max_gpu_batch", 26)),
                    worker_tag=f"W{wid}",
                )
                write_json_atomic(
                    done_path,
                    {
                        "task_id": tid,
                        "wid": wid,
                        "ok": True,
                        "elapsed": round(time.time() - t0, 1),
                        "outputs": outputs,
                    },
                )
            except Exception as exc:
                tb = traceback.format_exc()[-1500:]
                print(f"[W{wid}] ERROR on {tid}: {exc}\n{tb}", flush=True)
                write_json_atomic(done_path, {"task_id": tid, "wid": wid, "ok": False, "error": str(exc), "tb": tb})
    finally:
        repl_pool.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
