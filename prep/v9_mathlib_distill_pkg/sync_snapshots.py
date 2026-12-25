"""Periodic heartbeat snapshot copier so RESULTS_DIR and OUTROOT always hold live V9 scoreboards."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

outroot = Path(os.environ.get("OUTROOT", "/trisol/output"))
res_dir = Path(os.environ.get("RESULTS_DIR", str(outroot / "results")))
work_dir = Path(os.environ.get("WORK_DIR", "/tmp/rsi_v9_work"))

res_dir.mkdir(parents=True, exist_ok=True)
for fname in (
    "ablation_scoreboard_v9.json",
    "ablation_scoreboard.json",
    "winning_recipe_v9.json",
    "winning_recipe.json",
    "hard_goedel_verify_stats_v9.json",
    "events.jsonl",
    "golden_stats.json",
):
    src = work_dir / fname
    if src.is_file():
        shutil.copy2(src, res_dir / fname)
        shutil.copy2(src, outroot / fname)
