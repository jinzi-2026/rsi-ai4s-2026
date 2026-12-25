import glob
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
work_dir = Path(os.environ["WORK_DIR"])
outroot = Path(os.environ["OUTROOT"])
res_dir = Path(os.environ["RESULTS_DIR"])
traj_dir = Path(os.environ["TRAJ_DIR"])
if "--manifest-only" in sys.argv:
 manifest = {str(p.relative_to(outroot)): {"size_bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(list(res_dir.glob("*")) + list(traj_dir.glob("*"))) if p.is_file()}
 (outroot / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
 raise SystemExit(0)
seen_hashes = set()
merged = []
by_source = Counter()
by_turns = Counter()
for p in sorted(work_dir.glob("worker_*_trajs.jsonl")):
 with p.open("r", encoding="utf-8") as f:
  for ln in f:
   ln = ln.strip()
   if not ln:
    continue
   try:
    r = json.loads(ln)
   except Exception:
    continue
   tcs = [m.get("tool_calls") for m in r.get("messages", []) if m.get("role") == "assistant"]
   sig = hashlib.sha256(json.dumps(tcs, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
   if sig in seen_hashes:
    continue
   seen_hashes.add(sig)
   merged.append(r)
   by_source[r.get("source", "unknown")] += 1
   by_turns[str(r.get("num_turns", 1))] += 1
merged_gz_traj = traj_dir / "sft_v5_merged.jsonl.gz"
with gzip.open(merged_gz_traj, "wt", encoding="utf-8", compresslevel=9) as gf:
 for r in merged:
  gf.write(json.dumps(r, ensure_ascii=False) + "\n")
if merged_gz_traj.stat().st_size < 16 * 1024 * 1024:
 (res_dir / "sft_v5_merged.jsonl.gz").write_bytes(merged_gz_traj.read_bytes())
hard_map = {}
for p in sorted(work_dir.glob("worker_*_hard_rl.jsonl")):
 with p.open("r", encoding="utf-8") as f:
  for ln in f:
   if ln.strip():
    try:
     d = json.loads(ln)
     hard_map[d["id"]] = d
    except Exception:
     pass
with (res_dir / "rl_hard_candidates.jsonl").open("w", encoding="utf-8") as fh:
 for d in hard_map.values():
  fh.write(json.dumps(d, ensure_ascii=False) + "\n")
worker_stats = {}
for p in sorted(work_dir.glob("worker_*_stats.json")):
 try:
  worker_stats[p.name] = json.loads(p.read_text(encoding="utf-8"))
 except Exception:
  pass
summary = {
 "total_unique_verified_trajectories": len(merged),
 "by_source": dict(by_source),
 "by_turns": dict(by_turns),
 "rl_hard_candidates_count": len(hard_map),
 "merged_gz_bytes": merged_gz_traj.stat().st_size,
 "worker_stats": worker_stats,
}
(res_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
(outroot / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
manifest = {}
for p in sorted(list(res_dir.glob("*")) + list(traj_dir.glob("*"))):
 if p.is_file():
  rel = str(p.relative_to(outroot))
  manifest[rel] = {
   "size_bytes": p.stat().st_size,
   "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
  }
(outroot / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("FINAL_MERGE_SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)
