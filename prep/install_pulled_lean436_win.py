"""Unpack pulled `g-u040a622a-mathlib-v4360` archives on Windows, build `REPL/repl`
offline using Lean's bundled `clang.exe`/`leanc.exe`, and run official `rsijudge`
self-test (`status == "proved"`).

Usage:
  D:\\miniconda3\\python.exe -u -X utf8 install_pulled_lean436_win.py `
      --pulled-dir "D:\\vibe math\\rsi-ai4s-2026\\prep\\pulled_mathlib436"
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path


def extract_zst_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    # Windows 11 built-in bsdtar (`C:\Windows\System32\tar.exe`) natively supports `.tar.zst`!
    sys_tar = Path(r"C:\Windows\System32\tar.exe")
    tar_bin = str(sys_tar) if sys_tar.is_file() else (shutil.which("tar") or "tar")
    t0 = time.time()
    print(f"Extracting {archive.name} -> {dest} via {tar_bin} ...", flush=True)
    proc = subprocess.run([tar_bin, "-xf", str(archive), "-C", str(dest)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tar extract failed (rc={proc.returncode}): {proc.stderr[:500]}")
    print(f"  extracted in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulled-dir", required=True)
    ap.add_argument(
        "--workspace",
        default=r"D:\vibe math\rsi-ai4s-2026\handoff\ai4s-kit\data\lean_prover\workspace",
    )
    args = ap.parse_args()

    pulled = Path(args.pulled_dir).resolve()
    win_tc_tar = pulled / "lean-4.36.0-windows.tar.zst"
    ws_tar = pulled / "ws436_portable_oleans.tar.zst"
    if not win_tc_tar.is_file():
        raise FileNotFoundError(f"Missing {win_tc_tar}")
    if not ws_tar.is_file():
        raise FileNotFoundError(f"Missing {ws_tar}")

    # 1. Unpack Windows Lean 4.36.0 toolchain into ~/.elan/toolchains/leanprover--lean4---v4.36.0
    tc_dest = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0"
    lean_exe = tc_dest / "bin" / "lean.exe"
    if not lean_exe.is_file():
        tmp_tc = pulled / "_tmp_tc"
        if tmp_tc.exists():
            shutil.rmtree(tmp_tc)
        extract_zst_tar(win_tc_tar, tmp_tc)
        # Official lean-4.36.0-windows.tar.zst may have a single top-level `lean-4.36.0-windows/` folder
        found_lean = list(tmp_tc.rglob("bin/lean.exe"))
        if not found_lean:
            raise RuntimeError(f"bin/lean.exe not found after extracting {win_tc_tar}")
        src_root = found_lean[0].parent.parent
        if tc_dest.exists():
            shutil.rmtree(tc_dest)
        tc_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_root), str(tc_dest))
        shutil.rmtree(tmp_tc, ignore_errors=True)
    print("Lean toolchain ready:", subprocess.run([str(lean_exe), "--version"], capture_output=True, text=True).stdout.strip(), flush=True)

    # 2. Unpack portable Mathlib v4.36.0 + REPL workspace
    ws = Path(args.workspace).resolve()
    existing_oleans = len(list(ws.rglob("*.olean"))) if ws.is_dir() else 0
    if existing_oleans < 9000:
        sys_tar = Path(r"C:\Windows\System32\tar.exe")
        tar_bin = str(sys_tar) if sys_tar.is_file() else (shutil.which("tar") or "tar")
        ws.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"Extracting {ws_tar.name} -> {ws} via {tar_bin} ...", flush=True)
        proc = subprocess.run([tar_bin, "-xf", str(ws_tar), "-C", str(ws)], capture_output=True, text=True)
        existing_oleans = len(list(ws.rglob("*.olean")))
        if proc.returncode != 0 and existing_oleans < 9000:
            raise RuntimeError(f"tar extract failed (rc={proc.returncode}, oleans={existing_oleans}): {proc.stderr[:500]}")
        if proc.returncode != 0:
            print(f"  note: tar non-critical symlink warning ignored (oleans={existing_oleans}): {proc.stderr.strip()}", flush=True)
        print(f"  extracted {existing_oleans} .olean files in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"Workspace already unpacked ({existing_oleans} .olean files in {ws})", flush=True)

    # Rewrite lake-manifest.json & lakefile.toml from git->path so Lake builds 100% offline without calling git
    import json

    manifest_path = ws / "lake-manifest.json"
    if manifest_path.is_file():
        mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        new_pkgs = []
        for entry in mdata.get("packages", []):
            name = entry["name"]
            new_pkgs.append(
                {
                    "type": "path",
                    "name": name,
                    "scope": entry.get("scope", ""),
                    "inherited": entry["inherited"],
                    "configFile": entry.get("configFile", "lakefile.toml"),
                    "manifestFile": entry.get("manifestFile", "lake-manifest.json"),
                    "dir": f".lake/packages/{name}",
                    "copy": False,
                }
            )
        mdata["packages"] = new_pkgs
        manifest_path.write_text(json.dumps(mdata, indent=2) + "\n", encoding="utf-8")

    (ws / "lakefile.toml").write_text(
        'name = "LeanProverWorkspace"\n\n'
        '[[require]]\nname = "mathlib"\npath = ".lake/packages/mathlib"\n\n'
        '[[require]]\nname = "REPL"\npath = ".lake/packages/REPL"\n',
        encoding="utf-8",
    )

    lake_exe = tc_dest / "bin" / "lake.exe"
    print(f"Building REPL/repl offline via {lake_exe} ...", flush=True)
    t0 = time.time()
    env = dict(os.environ)
    env["PATH"] = str(tc_dest / "bin") + os.pathsep + env.get("PATH", "")
    proc = subprocess.run([str(lake_exe), "build", "REPL/repl"], cwd=str(ws), env=env, capture_output=True, text=True, timeout=600)
    print(proc.stdout[-800:], proc.stderr[-800:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"lake build REPL/repl failed (rc={proc.returncode})")
    print(f"REPL built in {time.time() - t0:.1f}s", flush=True)

    # 3. Official rsijudge LeanProverTopic self-test (single REPL) with Windows POSIX shim
    import signal
    import sys

    if sys.platform == "win32":
        if not hasattr(signal, "SIGKILL"):
            signal.SIGKILL = 9  # type: ignore[attr-defined]
        import rsijudge.topics.lean_prover.lean as _rs_lean
        import rsijudge.topics.lean_prover.repl as _rs_repl

        def _win_kill_group(p: subprocess.Popen) -> None:
            if p.poll() is None:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                try:
                    p.kill()
                except OSError:
                    pass
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

        _rs_lean.kill_group = _win_kill_group
        _rs_repl.kill_group = _win_kill_group
        _rs_lean._ENV_KEEP = tuple(set(_rs_lean._ENV_KEEP) | {"USERPROFILE", "TEMP", "TMP", "PATHEXT", "COMSPEC"})

    repl_candidates = list((ws / ".lake" / "packages").glob("*/.lake/build/bin/repl.exe"))
    if repl_candidates:
        repl_bin_dir = repl_candidates[0].resolve().parent
        # Clean up any duplicate DLLs copied earlier; placing repl_v436.exe in tc_dest/bin gives it ../lib/lean sysroot!
        for dll in repl_bin_dir.glob("*.dll"):
            dll.unlink(missing_ok=True)
        repl_in_tc = tc_dest / "bin" / "repl_v436.exe"
        shutil.copy2(repl_candidates[0], repl_in_tc)
        os.environ["RSIJUDGE_LEAN_REPL"] = str(repl_in_tc)
    os.environ["HOME"] = str(Path.home())
    os.environ["ELAN_HOME"] = str(Path.home() / ".elan")
    os.environ["PATH"] = str(tc_dest / "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ["RSIJUDGE_LEAN_REPLS"] = "1"
    os.environ["RSIJUDGE_LEAN_COMPILES"] = "1"
    os.environ["RSIJUDGE_LAKE"] = str(lake_exe)
    os.environ["RSIJUDGE_LEAN_WORKSPACE"] = str(ws)
    from rsijudge.topics.lean_prover.topic import LeanProverTopic

    topic = LeanProverTopic(data_dir=ws.parent)
    try:
        t0 = time.time()
        res = topic._lean_check({"statement": "theorem rsijudge_selftest : (2 : ℕ) + 2 = 4 := by sorry"}, "norm_num")
        print(f"rsijudge _lean_check selftest ({time.time()-t0:.1f}s):", res, flush=True)
        if res.get("status") != "proved":
            raise RuntimeError(f"Selftest did not return proved: {res}")
        ok, reason = topic.verify("theorem rsijudge_selftest : (2 : ℕ) + 2 = 4 := by sorry", "norm_num")
        print("rsijudge verify selftest:", ok, reason, flush=True)
        if not ok:
            raise RuntimeError(f"verify selftest failed: {reason}")
    finally:
        topic.close()
    print("ALL WINDOWS LEAN 4.36.0 + MATHLIB v4.36.0 + REPL SELFTESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
