import json,re,hashlib
from pathlib import Path
base=Path(r'D:\vibe math\rsi-ai4s-2026\prep\data')
def norm(s):
    s=re.sub(r'\s+',' ',s.strip())
    # remove theorem/lemma name to compare bodies
    s=re.sub(r'\b(theorem|lemma)\s+[^\s(:{\[]+','\\1 NAME',s)
    return s
def load(p):
    return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
test=load(base/'minif2f_test'/'train.jsonl'); valid=load(base/'minif2f_valid'/'train.jsonl'); g=load(base/'goedel_sft'/'train.jsonl')
for name,rows in [('test',test),('valid',valid)]:
    h={hashlib.sha256(norm(r['statement']).encode()).hexdigest():r['id'] for r in rows}
    hits=[]
    for r in g:
        k=hashlib.sha256(norm(r['statement']).encode()).hexdigest()
        if k in h: hits.append((r['id'],h[k]))
    print(name,'exact body overlap',len(hits),hits[:10])
# also check first line/theorem statement prefix 5-gram? skip
