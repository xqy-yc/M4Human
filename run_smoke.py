"""One-click PyCharm entry point for the M4Human smoke test.

Runs 2 train batches, 2 validation batches and 2 test batches with the
RT-Mesh model on a single GPU, using config_smoke.yaml.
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
    str(ROOT / "config_smoke.yaml"),
]
runpy.run_path(str(ROOT / "main1_multigpu_clean.py"), run_name="__main__")
