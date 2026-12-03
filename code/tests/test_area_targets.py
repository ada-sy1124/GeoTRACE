"""Execute real selection math in an isolated CPU worker, without a checkpoint."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_area_targets_reuse_single_area_selection(tmp_path):
    subprocess.run([sys.executable, str(ROOT/'tests/area_targets_worker.py'), str(tmp_path)],
                   cwd=ROOT, check=True)
