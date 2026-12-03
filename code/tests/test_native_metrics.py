"""Metric parity, resume, missing coordinates and the complete evaluation route."""
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoScale'), str(ROOT/'GeoRound'), str(ROOT)]
import native_metrics as metrics
from originals import read, write


def load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer(latitude=0., longitude=0.):
    return dict(text=f'{latitude:.4f}, {longitude:.4f}', finished=True,
                valid=True, coordinate=[latitude, longitude], token_ids=[1, 2])


@pytest.fixture
def toy_geodesic(monkeypatch):
    # Test routing/reduction without adding GPU-environment dependencies.
    # Production WGS84 scoring is unchanged; this is a known-distance test double.
    wgs = SimpleNamespace(Inverse=lambda a, b, c, d: dict(s12=100000*abs(a-c)))
    module = SimpleNamespace(Geodesic=SimpleNamespace(WGS84=wgs))
    monkeypatch.setitem(sys.modules, 'geographiclib', SimpleNamespace(geodesic=module))
    monkeypatch.setitem(sys.modules, 'geographiclib.geodesic', module)


def test_unchanged_standalone_formulas_and_permutations():
    # Fixture captured from the original two tools before their removal.
    old = read(ROOT/'tests/fixtures/native_metrics_legacy.json')
    mask = np.array(old['source_mask'], dtype=np.float32)
    grid = metrics.working_mask(mask, 2)
    np.testing.assert_array_equal(grid, old['grid'])
    shuffled = metrics.shuffle_mask(grid, 42, '00002_image', 1)
    np.testing.assert_array_equal(shuffled, old['shuffle'])
    np.testing.assert_array_equal(metrics.expand_mask(shuffled, mask.shape), old['expanded'])
    stats = metrics.mask_statistics(mask)
    for key, value in old['statistics'].items():
        assert stats[key] == value
    pairs = metrics.score_pairs({'I':.8, 'D':.2},
        [{'I':.3, 'D':.5}, {'I':.4, 'D':.6}, {'I':None, 'D':.1}], lambda x: x)
    assert pairs == old['pairs']
    components = metrics.score_components(.8, .2, stats['effective_area'])
    for key, value in old['components'].items():
        assert components['effective_area_score' if key == 'score' else key] == value


def test_effective_area_and_histogram_without_strength_normalization():
    large = np.full((32, 32), .2)
    small = np.zeros((32, 32), dtype=np.float32)
    small[:8] = .8
    assert small.mean() == pytest.approx(large.mean())
    assert metrics.mask_statistics(large)['effective_area'] == pytest.approx(1)
    assert metrics.mask_statistics(small)['effective_area'] == pytest.approx(.25)
    assert metrics.mask_statistics(small.astype(np.float64)*1e-250)['effective_area'] == pytest.approx(.25)
    assert metrics.mask_statistics(np.zeros((32, 32)))['effective_area'] == 0
    for i, d, a, score in [(0, 1, 1, 0), (1, 0, 0, 1), (.8, .2, .4, .7)]:
        assert metrics.score_components(i, d, a)['effective_area_score'] == pytest.approx(score)
    for draw in range(4):
        shuffled = metrics.shuffle_mask(small, 42, 'sample', draw)
        np.testing.assert_array_equal(np.sort(shuffled.ravel()), np.sort(small.ravel()))
    assert metrics.score_components(.8, None, .2)['effective_area_score'] is None


def test_cache_resume_append_offline_and_context_change(tmp_path):
    mask = np.arange(64, dtype=np.float32).reshape(8, 8)/63
    calls = []
    def generate(name, side, values):
        calls.append(name)
        return answer(float(values[0, 0]))
    args = (mask, '00000_image', 42, 2)
    path = tmp_path/'native_random.json'
    context = dict(prompt='geo', max_new_tokens=64)
    first, _ = metrics.random_controls(*args, 2, path, context, generate)
    assert len(calls) == 4
    second, _ = metrics.random_controls(*args, 2, path, context, generate)
    assert second == first and len(calls) == 4
    before = path.read_bytes()
    offline, _ = metrics.random_controls(*args, 3, path, context, generate, can_generate=False)
    assert offline[:2] == first and not offline[2]['I']['valid']
    assert path.read_bytes() == before and len(calls) == 4
    extended, _ = metrics.random_controls(*args, 3, path, context, generate)
    assert len(calls) == 6 and extended[:2] == first
    metrics.random_controls(*args, 3, path, dict(context, prompt='changed'), generate)
    assert len(calls) == 12
    assert not list(tmp_path.rglob('*.npy'))


def test_partial_draw_and_constant_mask_reuse(tmp_path):
    calls = []
    def interrupted(name, side, mask):
        calls.append(name)
        if side == 'D':
            raise RuntimeError('interrupted')
        return answer()
    args = (np.ones((8, 8), dtype=np.float32)*.2, 'image', 42, 2, 4,
            tmp_path/'native_random.json', {})
    with pytest.raises(RuntimeError):
        metrics.random_controls(*args, interrupted)
    def generate(name, side, mask):
        calls.append(name)
        return answer()
    draws, info = metrics.random_controls(*args, generate)
    assert calls == ['shuffle_0000_I', 'shuffle_0000_D', 'shuffle_0000_D']
    assert len(draws) == 4 and info['unique_random_masks'] == 1


def test_missing_scores_are_not_successful_deletions(toy_geodesic):
    ref = answer()
    invalid = dict(text='unable to parse a coordinate', valid=False, finished=True)
    native = dict(I=answer(), D=invalid)
    random = [dict(I=answer(.001), D=answer(1)), dict(I=answer(), D=invalid)]
    rows = metrics.native_summary(np.ones((32, 32)), native, random, ref, 'qwen3', [25, 200], 2)
    assert all(r['native_D'] is None and r['effective_area_score'] is None for r in rows)
    assert all(r['adjusted_gap'] is None and r['random_pair_coverage'] == .5 for r in rows)
    from scoring import score_observation
    assert score_observation(dict(answers=[invalid]), ref, 'qwen3', 25, 2)[0] is None


@pytest.mark.parametrize('tau', [25, 50, 100, 200])
def test_native_and_auc_share_all_output_rules(toy_geodesic, tau):
    from geo_scoring import DEFAULT_COORDINATES
    from scoring import score_observation
    ref = answer(10, 20)
    models = set(DEFAULT_COORDINATES) | {'internvl35'}
    for model in models:
        cases = [
            (answer(10, 20), 1.),
            (answer(11, 20), 1/(1+(100/tau)**2)),
            (dict(text='None', valid=False, finished=True), 0.),
            (dict(text=' None<eos>', valid=False, finished=True), 0.),
            (dict(text='None', valid=False, finished=False), None),
            (dict(text='unknown location', valid=False, finished=True), None),
            (dict(text='', valid=False, finished=False, error='not_evaluated'), None),
        ]
        cases.extend((answer(*coordinate), 0.) for coordinate in DEFAULT_COORDINATES.get(model, ()))
        for generated, expected in cases:
            auc = score_observation(dict(answers=[generated]), ref, model, tau, 2)[0]
            native = metrics.geographic_score(generated, ref, model, tau, 2)
            if expected is None:
                assert native is None and auc is None
            else:
                assert native == auc == pytest.approx(expected)
            # A zero-scoring output cannot make an invalid reference evaluable.
            assert metrics.geographic_score(generated, dict(ref, valid=False), model, tau, 2) is None


def test_zero_outputs_flow_into_shuffle_and_effective_area(toy_geodesic):
    ref = answer(10, 20)
    none = dict(text='None', valid=False, finished=True)
    default = answer(40.7128, -74.0060)
    native = dict(I=ref, D=none)
    controls = [dict(I=ref, D=default), dict(I=none, D=ref)]
    rows = metrics.native_summary(np.full((32, 32), .2), native, controls,
                                  ref, 'qwen3', [25, 50, 100, 200], 2)
    for row in rows:
        assert row['native_I'] == 1. and row['native_D'] == 0.
        assert row['native_gap'] == 1. and row['random_gap'] == 0.
        assert row['adjusted_gap'] == 1.
        assert row['random_pair_coverage'] == 1. and row['valid_random_pairs'] == 2
        assert row['effective_area_score'] == pytest.approx(.5)


def test_scoring_change_reuses_legacy_random_answers(tmp_path):
    mask = np.arange(64, dtype=np.float32).reshape(8, 8)/63
    context = dict(prompt='geo', max_new_tokens=64)
    grid = metrics.working_mask(mask, 2)
    points = {}
    for draw in range(2):
        expanded = metrics.expand_mask(metrics.shuffle_mask(grid, 42, 'image', draw), mask.shape)
        for side in ('I', 'D'):
            points[f'shuffle_{draw:04d}_{side}'] = dict(answer=answer(10, 20),
                mask_key=f'{side}:{metrics.array_digest(expanded)}')
    path = tmp_path/'native_random.json'
    write(path, dict(fingerprint=metrics.fingerprint(dict(context,
        protocol='native_shuffle_effective_area_v1', source=metrics.array_digest(mask),
        seed=42, grid_size=2, sample='image')), context=context, points=points))
    before = path.read_bytes()
    def unexpected_generation(*args):
        pytest.fail('A score-only change must reuse cached generated answers')
    draws, _ = metrics.random_controls(mask, 'image', 42, 2, 2, path, context, unexpected_generation)
    assert len(draws) == 2 and all(d[side]['valid'] for d in draws for side in ('I', 'D'))
    assert path.read_bytes() == before


def test_token_score_uses_selected_original_positions_without_corr_weights():
    from scoring import selected_token_score
    positions = [0, 2, 5]
    logp = [math.log(.01), math.log(.25), math.log(1.)]
    assert selected_token_score(logp, positions, [2, 5]) == pytest.approx(.5)
    # Unselected tokens remain in the TF prefix, but do not enter the score.
    logp[0] = math.log(.99)
    assert selected_token_score(logp, positions, [2, 5]) == pytest.approx(.5)
    assert selected_token_score(logp, positions, []) is None
    assert selected_token_score(logp, positions, None) == pytest.approx((.99*.25)**(1/3))


def test_legacy_full_answer_scalar_is_not_reused_as_selected_score(toy_geodesic):
    from scoring import summarize_sample
    from originals import evaluation_imports
    _, auc, _ = evaluation_imports()
    point = dict(Token=.8, distance=dict(answers=[answer()]))
    curves = [dict(area=area, I=point, D=point) for area in (0., 1.)]
    row, = summarize_sample(curves, dict(I=point, D=point), [point], answer(),
                            'qwen3', [50], 2, [1], auc)
    assert row['Token_I'] is None and row['Token_D'] is None
    assert row['Token_C_I'] is None and row['Token_C_D'] is None
    assert not any(key.startswith('Token_full') for key in row)


def test_report_uses_matched_native_and_random_denominators(tmp_path):
    report = load('GeoScale/report.py', 'native_report_test').report
    runs = [tmp_path/'a', tmp_path/'b']
    for run in runs:
        write(run/'experiment.json', {})
        for index in range(2):
            ni = .8 if index == 0 else None
            row = dict(sample=f'{index:05d}_image', model='Qwen8B', tau=50., p=2., mask_type='grid',
                Geo_I=.9, Geo_D=.1, Token_I=.7, Token_D=.3, Token_full_I=.99, Token_full_D=.01,
                Token_full_C_I=.98, Token_full_I_n=2,
                native_I=ni, native_D=.2, native_gap=.6 if ni else None,
                effective_area=.3, effective_area_score=.75 if ni else None,
                effect_score=.8 if ni else None, area_score=.7,
                effect_contribution=.4 if ni else None, area_contribution=.35,
                random_native_gap=.6 if ni else None, random_gap=.1, adjusted_gap=.5 if ni else None,
                random_draws=2, valid_random_pairs=1, random_pair_coverage=.5)
            if run == runs[1] and index == 0:
                row['adjusted_gap'] = None
            write(run/'evaluation'/row['sample']/'scores.json', [row])
    rows = report(runs, tmp_path/'summary')
    for row in rows:
        assert row['Token_I'] == .7 and row['Token_D'] == .3
        assert not any(key.startswith('Token_full') for key in row)
        assert row['native_I_n'] == row['native_D_n'] == row['effective_area_n'] == 1
        assert row['Native_coverage'] == .5
        assert row['effective_area_score'] == pytest.approx(
            (row['native_I']-row['native_D']+1)/4+(1-row['effective_area'])/2)
        if row['cohort'] == 'paired_common':
            assert row['adjusted_gap'] is None and row['Random_scored_samples'] == 0
    assert (tmp_path/'summary/native_comparison.csv').is_file()
    for name in ('comparison.csv', 'samples.csv', 'common_samples.json'):
        assert 'Token_full' not in (tmp_path/'summary'/name).read_text()
    # Generating a new report does not rewrite historical per-image scores.
    assert 'Token_full_I' in read(runs[0]/'evaluation/00000_image/scores.json')[0]


def test_all_routes_keep_random_options_out_of_attribution():
    scale = load('GeoScale/run.py', 'native_options_test')
    from originals import runner
    for model in runner.MODELS:
        for core in ('distance', 'tf', 'raw', 'attnlrp', 'llavacam', 'tam'):
            base = ['--model', model, '--core', core, '--output_dir', '/tmp/native-route']
            extra, args = scale.arguments(base+['--num_random', '8', '--random_grid_size', '32'])
            assert extra.num_random == 8 and extra.random_grid_size == 32
            assert runner.recipe(args) == runner.recipe(scale.arguments(base)[1])
    assert scale.arguments(base)[0].num_random == 16
    with pytest.raises(SystemExit):
        scale.arguments(base+['--num_random', '-1'])


@pytest.mark.parametrize('core', ['distance', 'tf', 'raw', 'attnlrp', 'llavacam', 'tam'])
def test_full_evaluator_reuses_model_and_native_points(tmp_path, monkeypatch, toy_geodesic, core):
    import torch
    rescore = load('GeoScale/rescore.py', 'native_full_test')
    mask = np.arange(16, dtype=np.float32).reshape(4, 4)/15
    source, target, out = tmp_path/'source', tmp_path/'target', tmp_path/'out'
    sample = '00000_image'
    directory = source/sample
    reference = dict(answer(), prompt='natural', image_path='/images/image.png')
    write(source/'config.json', dict(model='qwen3', prompt='natural', image_folder='/images',
                                    mask_type='grid', dtype='float32'))
    write(directory/'reference.json', reference)
    write(directory/'token_selection.json', dict(positions=[0], reference_position_offset=0))
    write(target/'config.json', read(source/'config.json'))
    write(target/sample/'reference.json', reference)
    # A different attribution target, with leading-token removal and corr weights.
    # Evaluation must use the mapped original position, without its corr weight.
    write(target/sample/'token_selection.json', dict(positions=[0], reference_position_offset=1,
                                                   weights=[.2]))
    write(directory/'metrics.json', dict(status='ok', attribution_seconds=2.))
    np.save(directory/'source_mask.npy', mask)
    dest = out/'evaluation'/sample
    write(dest/'geo_reference.json', dict(answer(), prompt='geo', max_new_tokens=64))
    keys = ['X', 'B', 'native_I', 'native_D', 'curve_I_2', 'curve_D_2']
    probabilities = {'X': [.9, .8], 'B': [.3, .2], 'native_I': [.75, .65],
                     'native_D': [.45, .35], 'curve_I_2': [.6, .7], 'curve_D_2': [.4, .3]}
    for n, key in enumerate(keys):
        write(dest/'points'/f'{key}.json', dict(distance=dict(answers=[answer(n*.1)]),
            geographic_prompt='geo', geographic_max_new_tokens=64,
            perturbation_baseline=dict(blur_mode='gaussian', blur_scale=1.),
            token_prompt='natural', reference_token_ids=[1, 2],
            token_logp=[math.log(p) for p in probabilities[key]], token_positions=[0, 1]))
    # Saved scalar scores are old; reduction must use the cached probabilities.
    write(dest/'scores.json', [dict(Token_I=.123, Token_D=.456)])
    # Existing costs predate the random-counter keys.
    write(dest/'costs.json', dict(new_coordinate_calls=7))
    labels = np.repeat(np.repeat(np.arange(4).reshape(2, 2), 2, 0), 2, 1)
    np.savez_compressed(dest/'evaluation_grid.npz', labels=labels, order=np.arange(4))
    def ranking(*args):
        return labels, np.arange(4), np.zeros(4), [0, 2, 4], np.linspace(0, 1, 5)
    def auc(areas, values):
        integral = sum((x1-x0)*(y0+y1)/2 for x0, x1, y0, y1 in
                       zip(areas[:-1], areas[1:], values[:-1], values[1:]))
        return dict(value=float(integral), lower=0., upper=1., valid_points=3)
    def token_support(*args):
        return SimpleNamespace(positions=[0, 1])  # no TF call available: must use cache
    monkeypatch.setattr(rescore, 'evaluation_imports', lambda: (token_support, auc, ranking))
    monkeypatch.setattr(rescore, 'geographic_settings', lambda *args: ('geo', 64))
    monkeypatch.setattr(rescore, 'load_model_masks', lambda d: mask[None])
    pixels = []
    space = SimpleNamespace(x=torch.ones(1, 3, 4, 4), b=torch.zeros(1, 3, 4, 4),
        resolution=(4, 4), image=SimpleNamespace(size=(4, 4)), teacher=None)
    class Channel:
        def __init__(self, *args, **kwargs):
            pass
        def generate(self, value, *args):
            pixels.append(value.numpy().copy())
            return answer(float(value[0, 0, 0, 0]))
    monkeypatch.setitem(sys.modules, 'space', SimpleNamespace(prepare=lambda *args: space))
    monkeypatch.setitem(sys.modules, 'records', SimpleNamespace(seed_all=lambda *a: None, model_devices=lambda *a: []))
    monkeypatch.setitem(sys.modules, 'geography', SimpleNamespace(CoordinateChannel=Channel))
    monkeypatch.setitem(sys.modules, 'representations', SimpleNamespace(project_mask=lambda m, *args: m))
    options = SimpleNamespace(start_sample=0, max_samples=1, random_samples=0, model='Qwen8B', core=core,
        seed=42, model_path='/model', model_cache='/cache', dtype='float32', device_map='auto',
        image_folder='/images', probe_max_new_tokens=None, eval_grid_size=2, eval_steps=2, mask_type='grid')
    extra = SimpleNamespace(taus=[25, 50, 100, 200], p=2, geography_only=False, num_random=2, random_grid_size=2)
    state = dict(loaded=(object(), None, None), eval_args=SimpleNamespace(), runtime={})
    rescore.evaluate(options, extra, source, target, out, model_state=state)
    assert len(pixels) == 4  # two I/D draws, not repeated for four taus
    np.testing.assert_allclose(pixels[0]+pixels[1], 1)
    costs = read(dest/'costs.json')
    assert costs['new_random_coordinate_calls'] == 4 and costs['new_coordinate_calls'] == 11
    assert costs['new_token_tf_calls'] == 0
    rows = read(dest/'scores.json')
    assert len(rows) == 4 and all(r['effective_area_score'] is not None for r in rows)
    assert all(r['random_pair_coverage'] == 1 for r in rows)
    for row in rows:
        assert row['selected_tokens'] == 1
        assert row['Token_I'] == pytest.approx(2/3)
        assert row['Token_D'] == pytest.approx(1/3)
        assert row['Token_C_I'] == pytest.approx(.65)
        assert row['Token_C_D'] == pytest.approx(.35)
        assert row['token_endpoint_status'] == 'ok'
        assert row['token_endpoint_gap'] == pytest.approx(.6)
        assert not any(key.startswith('Token_full') for key in row)
    assert read(dest/'targets.json')['selected_positions'] == [1]
    assert read(out/'experiment.json')['token_target_mode'] == 'explicit_shared'
    assert read(out/'experiment.json')['endpoint_normalization'] == dict(
        Token_AUC=True, Geo_AUC=False, Token_native=False, Geo_native=False)
    before = (directory/'source_mask.npy').read_bytes()
    rescore.evaluate(options, extra, source, target, out, model_state=state)
    assert len(pixels) == 4 and read(dest/'costs.json')['new_random_coordinate_calls'] == 4
    assert (directory/'source_mask.npy').read_bytes() == before
    extra.num_random = 3
    extra.geography_only = True
    # Changing only the selected token set reuses cached per-token probabilities.
    write(target/sample/'token_selection.json', dict(positions=[0], reference_position_offset=0,
                                                   weights=[7.]))
    rescore.evaluate(options, extra, source, target, out, model_state=state)
    assert len(pixels) == 4
    assert read(dest/'scores.json')[0]['random_pair_coverage'] == pytest.approx(2/3)
    updated = read(dest/'scores.json')[0]
    assert updated['Token_I'] == pytest.approx(.5)
    assert updated['Token_C_I'] == pytest.approx(.75)
    assert updated['Geo_I'] == rows[0]['Geo_I'] and updated['Geo_D'] == rows[0]['Geo_D']
    assert read(dest/'costs.json')['new_token_tf_calls'] == 0
    assert (out/'summary/native_comparison.csv').is_file()
    # A new spatial order invalidates curve points even when cell counts match.
    # Original/native points remain reusable; only the two curve points need TF
    # and coordinate generation. The full fixed prefix still determines TF.
    tf_calls = []
    def regenerated_support(*args):
        def logprobs(value):
            tf_calls.append(1)
            return torch.tensor([math.log(.6), math.log(.5)])
        return SimpleNamespace(positions=[0,1], token_logprobs=logprobs)
    new_order = np.arange(4)[::-1].copy()
    def changed_ranking(*args):
        return labels, new_order, np.zeros(4), [0,2,4], np.linspace(0,1,5)
    monkeypatch.setattr(rescore, 'evaluation_imports', lambda: (regenerated_support, auc, changed_ranking))
    extra.geography_only, extra.num_random = False, 0
    rescore.evaluate(options, extra, source, target, out, model_state=state)
    assert len(pixels) == 6 and len(tf_calls) == 2
    rescore.evaluate(options, extra, source, target, out, model_state=state)
    assert len(pixels) == 6 and len(tf_calls) == 2
    # An explicitly recorded scale-4 blur is never accepted as the fixed blur.
    blur_path = dest/'points/B.json'
    old_blur = read(blur_path)
    old_blur['perturbation_baseline']['blur_scale'] = 4.
    write(blur_path, old_blur)
    rescore.evaluate(options, extra, source, target, out, model_state=state)
    assert len(pixels) == 7 and len(tf_calls) == 3
    assert read(blur_path)['perturbation_baseline']['blur_scale'] == 1.
    # A same-family checkpoint of a different size must fail before generation.
    write(target/'config.json', dict(read(target/'config.json'), model_path='/Qwen3-VL-32B-Instruct'))
    with pytest.raises(ValueError, match='same checkpoint'):
        rescore.evaluate(options, extra, source, target, out, model_state=state)
    assert len(pixels) == 7
