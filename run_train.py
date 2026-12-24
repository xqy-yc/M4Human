"""One-click PyCharm entry point for full M4Human training.

Uses config.yaml (p1 full dataset, s3 cross-action split, 100 epochs) on a
single GPU.  Reduce dataset.scale to p2/p3 in config.yaml for faster runs.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.argv = [
    str(ROOT / "main1_multigpu_clean.py"),
    "--config",
    str(ROOT / "config.yaml"),
]
runpy.run_path(str(ROOT / "main1_multigpu_clean.py"), run_name="__main__")
