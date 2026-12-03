"""Entry modules coexist without sys.path-dependent aliases or checkpoints."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]

def test_runtime_imports():
    script = """
import code
assert hasattr(code, 'InteractiveConsole')
from GeoScale import run, rescore
from GeoToken_Weight.sources.v3 import main as candidate
from GeoToken_Weight.sources.raw import experiment as raw
from GeoTC import main as baseline, llava_cam, attnlrp, tam_method
from GeoToken_Weight.sources.v3.space import Teacher as candidate_teacher
from GeoTC.space import Teacher as baseline_teacher
assert candidate_teacher.__module__ == 'GeoToken_Weight.sources.v3.raw.adapters'
assert baseline_teacher.__module__ == 'GeoTC.raw.adapters'
from GeoScale import prompt
from GeoRound.prompt_runtime import configuration
assert configuration is prompt
"""
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, check=True)


def test_entrypoints_without_pythonpath():
    import os
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    for name in ('run', 'area', 'report'):
        subprocess.run([sys.executable, str(ROOT/'GeoScale'/f'{name}.py'), '--help'],
                       cwd='/tmp', env=env, check=True, stdout=subprocess.DEVNULL)
