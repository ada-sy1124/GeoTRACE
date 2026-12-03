"""Keep real HF model/processor tests isolated from the launcher's module names."""
from pathlib import Path
import os
import subprocess
import sys


def test_native_pan_scan_and_baseline_geometry():
    worker = Path(__file__).with_name('pan_scan_worker.py')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    subprocess.run([sys.executable, str(worker)], env=env, check=True)
