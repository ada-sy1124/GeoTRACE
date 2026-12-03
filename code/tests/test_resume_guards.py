"""Prevent mixed runs, overwritten prompts and skipped new area targets."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoRound'), str(ROOT/'GeoScale'), str(ROOT)]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


resume = load('GeoToken_Weight/resume.py', 'fixed_resume_guards')


def args():
    from originals import runner, flags
    native = load('GeoToken_Weight/sources/v3/config.py', 'guard_config')
    public = runner.arguments(['--model', 'Qwen8B', '--core', 'distance',
                               '--output_dir', '/tmp/test-guards'])
    return native.arguments(flags(runner.recipe(public)['parameters'])+['--resume'])


@pytest.mark.parametrize('key,value', [
    ('seed', 73), ('lr', .03), ('probe_area', .2), ('probe_count', 16),
    ('geo_length_km', 100), ('attn_implementation', 'eager'),
    ('min_image_tiles', 4), ('max_new_tokens', 256),
    ('model_path', '/cache/Qwen3-VL-32B-Instruct'),
    ('data_sha256', 'different'), ('token_threshold', .1),
])
def test_resume_rejects_changed_experiment(tmp_path, key, value):
    current = args()
    current.data_sha256 = 'original'
    (tmp_path/'config.json').write_text(json.dumps(vars(current)))
    setattr(current, key, value)
    with pytest.raises(ValueError, match=key):
        resume.check_probe_resume(tmp_path, current)


def test_legacy_objectives_and_adaptive_masks_need_new_directory(tmp_path):
    current = args()
    for changes, error in (({'normalize_token_loss': 1}, 'Task objective'),
                           ({'weight': 0}, 'Task objective'),
                           ({'adaptive_regularization': 1}, 'adaptive_regularization')):
        (tmp_path/'config.json').write_text(json.dumps(dict(vars(current), **changes)))
        with pytest.raises(ValueError, match=error):
            resume.check_optimizer_resume(tmp_path, current)


def test_resume_allows_ranges_and_checkpoint_cache_relocation(tmp_path):
    current = args()
    (tmp_path/'config.json').write_text(json.dumps(vars(current)))
    current.start_sample, current.max_samples, current.random_samples = 20, 50, 0
    current.model_path = '/moved/Qwen3-VL-8B-Instruct'
    resume.check_optimizer_resume(tmp_path, current)


def test_changed_prompt_does_not_overwrite_saved_prompt(tmp_path, monkeypatch):
    from originals import runner
    path = tmp_path/'natural_prompt.txt'
    path.write_text('old prompt')
    monkeypatch.setattr(runner, 'arguments', lambda argv: SimpleNamespace(dry_run=False, resume=True))
    monkeypatch.setattr(runner, 'recipe', lambda a: dict(parameters={'prompt_file': str(path)}))
    monkeypatch.setattr(runner, 'constant', lambda *a: 'new prompt')
    with pytest.raises(ValueError, match='Attribution prompt changed'):
        runner.main([])
    assert path.read_text() == 'old prompt'


def test_area_resume_checks_each_requested_target(tmp_path):
    directory = tmp_path/'00000_image'
    target = directory/'probes/area_0.1'
    target.mkdir(parents=True)
    (directory/'metrics.json').write_text(json.dumps(dict(mode='area', status='area_measured')))
    for name, content in [('area_metrics.json', {'requested_probes': 32}),
                          ('attribution_selection.json', {}), ('summary.json', {})]:
        (target/name).write_text(json.dumps(content))
    assert resume.skip_sample(directory, True, [], mode='area', probe_areas=[.1])
    assert not resume.skip_sample(directory, True, [], mode='area', probe_areas=[.1,.2])
    assert not resume.skip_sample(directory, True, [], mode='area', probe_areas=[.1], probe_count=16)
    assert (target/'area_metrics.json').exists()


def test_area_entry_rejects_legacy_and_wrong_core():
    area = load('GeoScale/area.py', 'guard_area')
    base = ['--model','Qwen8B','--output_dir','/tmp/guard-area','--dry_run']
    for extra in ([], ['--area_step','.01'], ['--probe_areas','.2','--core','raw']):
        with pytest.raises(SystemExit):
            area.command(base+extra)


def test_legacy_blur_metadata_is_checked():
    from blur_baseline import cache_matches_baseline
    assert cache_matches_baseline({})
    assert cache_matches_baseline({'perturbation_baseline': {'blur_scale': 1.}})
    assert not cache_matches_baseline({'perturbation_baseline': {'blur_scale': 4.}})
    assert not cache_matches_baseline({'blur_mode': 'mean'})
    assert not cache_matches_baseline({'blur_scale': 0.})
    assert not cache_matches_baseline({}, {'blur_scale': 4.})
    assert cache_matches_baseline({'perturbation_baseline': {'blur_scale': 1.}}, {'blur_scale': 4.})


def test_backbone_options_reach_native_arguments():
    from originals import runner
    public = runner.arguments(['--model','Qwen8B','--core','raw','--output_dir','/tmp/guard',
                               '--enable_thinking','0'])
    assert runner.recipe(public)['parameters']['enable_thinking'] == 0
    with pytest.raises(SystemExit):
        runner.arguments(['--model','Qwen8B','--core','raw','--output_dir','/tmp/guard',
                          '--enable_thinking','1'])
