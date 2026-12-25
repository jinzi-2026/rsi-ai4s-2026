import glob, gzip, json, os, shutil
traj_dir = os.environ["TRAJ_DIR"]
res_dir = os.environ["RESULTS_DIR"]
work_dir = os.environ["WORK_DIR"]
stats = {}
total_rows = 0
for p in sorted(glob.glob(os.path.join(work_dir, "worker_*_stats.json"))):
 try:
  d = json.load(open(p, "r", encoding="utf-8"))
  stats[os.path.basename(p)] = d
  shutil.copy2(p, os.path.join(res_dir, os.path.basename(p)))
 except Exception:
  pass
for p in sorted(glob.glob(os.path.join(work_dir, "worker_*_trajs.jsonl"))):
 try:
  bn = os.path.basename(p)
  dst_gz = os.path.join(traj_dir, bn + ".gz")
  tmp_gz = dst_gz + ".tmp"
  cnt = 0
  with open(p, "rb") as fin, gzip.open(tmp_gz, "wb", compresslevel=6) as fout:
   for ln in fin:
    if ln.strip():
     fout.write(ln)
     cnt += 1
  os.replace(tmp_gz, dst_gz)
  total_rows += cnt
 except Exception:
  pass
json.dump({"synced_trajectories": total_rows, "workers": stats}, open(os.path.join(res_dir, "live_progress.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
