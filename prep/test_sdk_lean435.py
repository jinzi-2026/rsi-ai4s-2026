import sys, os, time
sys.path.insert(0, r'D:\miniconda3\Lib\site-packages')
from rsijudge.topics.lean_prover.topic import LeanProverTopic
from rsijudge.topics.lean_prover import lean as L
# build LEAN_PATH from the existing mathlib workspace
root = r'D:\vibe math\theory\jin_wishart_formalization'
deps = ['aesop','batteries','Cli','importGraph','LeanSearchClient','plausible','proofwidgets','Qq','mathlib']
parts = [os.path.join(root,'.lake','build','lib','lean')]
for d in deps:
    p = os.path.join(root,'.lake','packages',d,'.lake','build','lib','lean')
    if os.path.isdir(p): parts.append(p)
os.environ['LEAN_PATH'] = ';'.join(parts)
t = LeanProverTopic(data_dir=r'D:\vibe math\rsi-ai4s-2026\prep\data\minif2f_test')
stmt = 'theorem sdk_smoke_test : (2 : ℕ) + 2 = 4 := by sorry'
t0=time.time()
ok, reason = t.verify(stmt, 'norm_num')
print('verify', ok, repr(reason)[:500], 'seconds', round(time.time()-t0,1))
