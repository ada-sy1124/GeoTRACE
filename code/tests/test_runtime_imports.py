"""Import the independent entry paths in clean processes, without a checkpoint."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_and_evaluator_imports():
    script = '''
import sys
from pathlib import Path
r=Path.cwd()
sys.path[:0]=[str(r/'GeoScale'),str(r/'GeoRound'),str(r)]
from originals import evaluation_imports
evaluation_imports()
import rescore, geography, main, space
from config import arguments
from recipes import flags
from evaluate_run import standalone_values
from blur_baseline import settings
saved=dict(model='qwen3',model_path='/model',data_path='/data',image_folder='/images')
values=standalone_values(saved,'/tmp/eval',10,1,512)
# Match rescore.initialize(): blur settings are added after standalone_values.
values.update(settings(saved))
args=arguments(flags(values))
assert args.core=='tf' and args.probe_max_new_tokens==512
assert args.blur_mode=='gaussian' and args.blur_scale==1.0
'''
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, check=True)


def test_baseline_imports():
    script = '''
import sys
from pathlib import Path
r=Path.cwd()
sys.path[:0]=[str(r/'GeoTC'),str(r/'GeoRound'),str(r)]
import main, tam_method, attnlrp, llava_cam
'''
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, check=True)
