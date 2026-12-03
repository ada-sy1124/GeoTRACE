"""Coordinate exclusion must preserve prefixes and remove direct scored-token gradients."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_coordinate_exclusion_through_probe_selection_and_objective(tmp_path):
    subprocess.run([sys.executable, str(ROOT/'tests/coordinate_exclusion_worker.py'), str(tmp_path)],
                   cwd=ROOT, check=True)
