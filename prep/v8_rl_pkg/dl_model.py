import os, subprocess, sys, time
cands = sys.argv[1].split(",")
out_txt = sys.argv[2]
deadline = int(os.environ.get("JOB_DEADLINE", str(int(time.time()) + 18000)))
endpoints = ["https://huggingface.co", "https://hf-mirror.com"]
child = (
 "import os, sys; from huggingface_hub import snapshot_download; "
 "mid = sys.argv[1]; "
 "p = snapshot_download(mid, allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','*.jinja'], max_workers=4); "
 "st = [f for f in os.listdir(p) if f.endswith('.safetensors')]; "
 "sz = sum(os.path.getsize(os.path.join(p, f)) for f in st); "
 "assert st and sz > 3_000_000_000, f'bad shards {len(st)} sz={sz}'; "
 "open(sys.argv[2], 'w', encoding='utf-8').write(p.strip()); "
 "print('MODEL_READY', mid, p, 'shards=', len(st), 'gb=', round(sz/1e9, 2), flush=True)"
)
for mid in cands:
 mid = mid.strip()
 if not mid:
  continue
 for attempt in range(4):
  if time.time() > deadline - 1800:
   sys.exit(2)
  for ep in endpoints:
   env = dict(os.environ, HF_ENDPOINT=ep, HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="60")
   print(f"[dl] model={mid} attempt={attempt+1}/4 ep={ep}", flush=True)
   try:
    r = subprocess.run([sys.executable, "-u", "-c", child, mid, out_txt], env=env, timeout=720)
    if r.returncode == 0 and os.path.exists(out_txt):
     sys.exit(0)
   except subprocess.TimeoutExpired:
    print(f"[dl] timeout on {mid} via {ep}", flush=True)
  time.sleep(5 * (attempt + 1))
sys.exit(1)
