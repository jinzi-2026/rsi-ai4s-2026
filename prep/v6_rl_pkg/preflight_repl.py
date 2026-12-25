import os, sys, time
sys.path.insert(0, os.environ["PKG_DIR"])
from exact_repl_verifier import ExactReplPool

t0 = time.time()
tc_dir = os.environ["LEAN_TOOLCHAIN_DIR"]
extra = {
    "LEAN_SYSROOT": tc_dir,
    "LD_LIBRARY_PATH": os.path.join(tc_dir, "lib", "lean") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
    "PATH": os.path.join(tc_dir, "bin") + ":" + os.environ.get("PATH", ""),
}
pool = ExactReplPool(
    lake="DIRECT",
    repl_bin=os.environ["REPL_BIN"],
    workspace=os.environ["MATHLIB_WS"],
    size=1,
    timeout=45.0,
    env_extra=extra,
)
try:
    r1 = pool.lean_check("theorem pf_ok : (2 : ℕ) + 2 = 4 := by sorry", "norm_num", allow_sorry=False)
    assert r1.get("status") == "proved", f"Preflight #1 failed: {r1}"
    r2 = pool.lean_check("theorem pf_inc (a : ℝ) : a + 0 = a := by sorry", "have h : (1 : ℕ) = 1 := rfl\nsorry", allow_sorry=True)
    assert r2.get("status") == "incomplete" and len(r2.get("goals", [])) >= 1, f"Preflight #2 failed: {r2}"
    r3 = pool.lean_check("theorem pf_bad : True := by sorry", "exact `trivial", allow_sorry=False)
    assert r3.get("status") == "error", f"Preflight #3 failed: {r3}"
    r4 = pool.lean_query("#check Nat.Prime.two_le")
    assert any("Nat.Prime.two_le" in m.get("text", "") for m in r4.get("messages", [])), f"Preflight #4 lean_query failed: {r4}"
    print(f"PHASE1_REPL_AND_QUERY_PREFLIGHT_PASS in {time.time()-t0:.2f}s!", flush=True)
finally:
    pool.close()
