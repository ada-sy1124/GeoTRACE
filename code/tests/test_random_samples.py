"""Random cohorts stay identical through routing, resume, evaluation and reports."""
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoScale'), str(ROOT/'GeoRound'), str(ROOT)]
from sample_range import indices, samples, sampling_metadata


def options(**updates):
    return SimpleNamespace(**dict(dict(random_samples=0, start_sample=0, max_samples=30, seed=42), **updates))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_sequential_selection_unchanged():
    data = list(range(100))
    assert list(samples(data, options(start_sample=40, max_samples=3))) == [(40,40),(41,41),(42,42)]
    assert list(indices(100, options(start_sample=97, max_samples=0))) == [97,98,99]
    assert list(indices(100, options(start_sample=101))) == []
    assert sampling_metadata(options(data_path='/not/needed/in/sequential/mode')) == {}


def test_random_full_population_nested_counts_and_private_rng():
    state = random.getstate()
    selected = indices(1000, options(random_samples=30))
    assert len(selected) == len(set(selected)) == 30
    assert selected == sorted(selected) and max(selected) > 30
    assert selected == indices(1000, options(random_samples=30, start_sample=9999, max_samples=1))
    assert selected != indices(1000, options(random_samples=30, seed=43))
    assert set(selected) <= set(indices(1000, options(random_samples=100)))
    assert indices(3, options(random_samples=10)) == [0,1,2]
    assert indices(0, options(random_samples=10)) == []
    assert random.getstate() == state
    data = [f'row-{i}' for i in range(1000)]
    assert list(samples(data, options(random_samples=30))) == [(i, data[i]) for i in selected]


def test_metadata_counts_same_nonempty_jsonl_rows(tmp_path):
    path = tmp_path/'data.jsonl'
    path.write_text('\n'.join(json.dumps({'id':i})+'\n' for i in range(100)), encoding='utf-8')
    args = options(data_path=str(path), random_samples=10)
    metadata = sampling_metadata(args)
    assert metadata['dataset_size'] == 100
    assert metadata['sample_indices'] == indices(100, args)


def test_random_report_ignores_old_interval_and_unselected_cache(tmp_path):
    report = load('GeoScale/report.py', 'random_report').report
    expected = [40,72,95]
    runs = [tmp_path/'distance', tmp_path/'raw']
    for root in runs:
        write(root/'experiment.json', dict(random_samples=3, sample_indices=expected))
        for i in [0,1,*expected]:
            write(root/'evaluation'/f'{i:05d}_image'/'scores.json', [dict(model='Qwen8B',
                sample=f'{i:05d}_image', mask_type='grid', tau=50, p=2,
                Geo_I=.8 if i in expected else 0., Geo_D=.2)])
    summaries = report(runs, tmp_path/'summary', 0, 30)
    assert len(summaries) == 4
    assert all(r['attempted_saved_masks'] == 3 and r['Geo_I'] == .8 for r in summaries)
    # Historical sequential reports still obey their explicit interval.
    write(runs[0]/'experiment.json', {})
    sequential = report(runs[:1], tmp_path/'sequential', 0, 30)
    assert all(r['attempted_saved_masks'] == 2 for r in sequential)


def test_evaluator_uses_dataset_draw_not_completed_mask_pool(tmp_path, monkeypatch):
    rescore = load('GeoScale/rescore.py', 'random_rescore')
    data = tmp_path/'data.jsonl'
    data.write_text(''.join(json.dumps({'id':i})+'\n' for i in range(100)), encoding='utf-8')
    args = options(random_samples=10, data_path=str(data), model='Qwen8B', core='distance',
        probe_max_new_tokens=None, eval_grid_size=1, eval_steps=1, mask_type='grid',
        model_path=None, model_cache='/unused', dtype=None, device_map='auto')
    chosen = indices(100, args)
    missing = chosen[-1]
    invalid = chosen[-2]
    source, output = tmp_path/'attribution', tmp_path/'evaluated'
    write(source/'config.json', dict(model='qwen3', prompt='natural', geo_length_km=50))
    # Include unrelated old masks too. Never substitute these for missing/invalid draws.
    for i in range(100):
        if i == missing:
            continue
        name = f'{i:05d}_image'
        directory = source/name
        write(directory/'metrics.json', dict(status='invalid_reference' if i == invalid else 'ok'))
        write(directory/'reference.json', dict(prompt='natural', token_ids=[1], image_path='image.jpg'))
        write(directory/'geo_reference.json', dict(prompt='geo', text='None\n', finished=True,
            coordinate=None, valid=False, token_ids=[2]))
        np.save(directory/'source_mask.npy', np.ones((1,1), dtype=np.float32))
    def ranking(values, grid, steps, seed):
        return np.zeros((1,1),dtype=int), np.array([0]), np.array([1.]), [0,1], [0.,1.]
    def auc(areas, scores):
        return dict(value=None, lower=0., upper=1., valid_points=0)
    monkeypatch.setattr(rescore, 'evaluation_imports', lambda: (None, auc, ranking))
    monkeypatch.setattr(rescore, 'geographic_settings', lambda *args: ('geo',64))
    extra = SimpleNamespace(taus=[25,50,100,200], p=2, geography_only=True, random_grid_size=1)
    rescore.evaluate(args, extra, source, source, output)
    evaluated = sorted(int(p.parent.name.split('_')[0]) for p in output.glob('evaluation/*/scores.json'))
    assert evaluated == chosen[:-2]
    coverage = json.loads((output/'evaluation_coverage.json').read_text())
    assert coverage['sample_indices'] == chosen
    assert coverage['evaluated_masks'] == 8 and coverage['requested_samples'] == 10
    assert max(evaluated) > args.max_samples


def test_resume_works_without_removed_region_arguments(tmp_path):
    resume = load('GeoToken_Weight/resume.py', 'random_resume')
    args = SimpleNamespace(resume=True, mode='attribute', core='geo', probe_signal='distance',
        probe_answer_mode='coordinate', probe_max_new_tokens=64, random_samples=30)
    write(tmp_path/'config.json', dict(prompt='answer', probe_prompt='probe', probe_parser='parser',
        evaluation_protocol='protocol', probe_signal='distance', probe_answer_mode='coordinate',
        probe_max_new_tokens=64, random_samples=10))
    resume.check_probe_resume(tmp_path, args, 'probe', 'parser', 'answer', 'protocol')
    directory = tmp_path/'00042_image'
    write(directory/'metrics.json', dict(status='ok'))
    (directory/'overlay.png').write_bytes(b'completed')
    rows = []
    assert resume.skip_sample(directory, True, rows)
    assert rows == [dict(status='ok')]


def test_area_report_excludes_cached_unselected_probes(tmp_path):
    area = load('GeoToken_Weight/sources/v3/area_report.py', 'random_area_report')
    for i in (0,40,95):
        directory = tmp_path/f'{i:05d}_image'/'probes'
        write(directory/'summary.json', dict(observations=0, generation_calls=0, generation_seconds=0))
        (directory/'observations.jsonl').write_text('', encoding='utf-8')
    counts = area.aggregate(tmp_path, .05, selected_indices={40,95})
    assert counts['images'] == 2
