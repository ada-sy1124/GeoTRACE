"""Verify mask-only regularizer balancing and unchanged task/baseline routes."""
import ast
from copy import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'GeoToken_Weight/sources/v3'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


optimizer = load(SOURCE/'dual_optimizer.py', 'adaptive_optimizer_test')
recorder = load(SOURCE/'gradient_diagnostics.py', 'adaptive_recorder_test')


def settings(**overrides):
    return SimpleNamespace(**(dict(lr=.18, momentum=5., iterations=5, size=4,
        L1=80., L2=.1, L3=1000., gamma=.2, adaptive_regularization=1,
        reg_ratio_L1=.06, reg_ratio_L2=.0423, reg_ratio_L3=.225) | overrides))


def space_for(args, representation):
    # Execute the real Space.penalties implementation without importing any
    # backbone libraries. SAM areas are deliberately unequal.
    tree = ast.parse((SOURCE/'space.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Space')
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'penalties')
    sam = load(ROOT/'GeoToken_Weight/sources/raw/sam_optimizer.py', 'adaptive_sam_test')
    namespace = dict(copy=copy, sam_regularization=sam.regularization)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE/'space.py'), 'exec'), namespace)
    # Load the actual RAW BTV/decay/interpolation bodies, applying only the
    # project's existing CPU device adapter, as done by raw_functions().
    adapter_tree = ast.parse((SOURCE/'raw/hf_adapter.py').read_text())
    device = next(n for n in adapter_tree.body if isinstance(n, ast.ClassDef) and n.name == 'DevicePlacement')
    helpers = dict(ast=ast, torch=torch, F=F, math=math,
                   UpsamplingBilinear2d=torch.nn.UpsamplingBilinear2d, _device=torch.device('cpu'))
    exec(compile(ast.Module(body=[device], type_ignores=[]), 'device_adapter', 'exec'), helpers)
    helper_tree = ast.parse((SOURCE/'raw/methods_helper.py').read_text())
    helper_tree.body = [n for n in helper_tree.body if isinstance(n, ast.FunctionDef)
                        and n.name in ('exp_decay', 'bilateral_tv_norm', 'upscale')]
    helper_tree = ast.fix_missing_locations(helpers['DevicePlacement']().visit(helper_tree))
    exec(compile(helper_tree, str(SOURCE/'raw/methods_helper.py'), 'exec'), helpers)
    labels = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 1], [2, 2, 2, 1], [2, 2, 2, 1]])
    regions = None
    if representation == 'sam':
        regions = SimpleNamespace(areas=torch.bincount(labels.flatten()).float()/16,
            regularization_grid=lambda r, size: F.interpolate(
                r.flatten()[labels][None, None], size=(size, size), mode='bilinear', align_corners=True))
    shape = (1, 1, 1, 3) if regions else (1, 1, 4, 4)
    space = SimpleNamespace(args=args, regions=regions, resolution=(8, 8),
        x=torch.linspace(0., 1., 3*8*8).reshape(1, 3, 8, 8),
        initial=lambda: torch.ones(shape), source_mask=lambda r: 1-r,
        raw=helpers)
    space.penalties = lambda r, step, unit=False: namespace['penalties'](space, r, step, unit)
    return space


@pytest.mark.parametrize('representation', ['grid', 'sam'])
def test_real_penalty_units_and_all_three_ratios(representation):
    args = settings()
    original_args = vars(args).copy()
    space = space_for(args, representation)
    n = space.initial().numel()*2
    r = torch.linspace(.2, .95, n).reshape((2, *space.initial().shape)).requires_grad_()
    m = r[0]*r[1]
    fixed = space.penalties(m, 3)
    unit = space.penalties(m, 3, unit=True)
    for actual, base, coefficient in zip(fixed, unit, (80., 1000., .1*math.exp(-.6))):
        torch.testing.assert_close(actual, base*coefficient)
        old_gradient, = torch.autograd.grad(actual, r, retain_graph=True)
        unit_gradient, = torch.autograd.grad(base, r, retain_graph=True)
        torch.testing.assert_close(old_gradient, unit_gradient*coefficient, rtol=2e-5, atol=2e-6)
    assert vars(args) == original_args
    task = torch.linspace(-.1, .8, n).reshape_as(r)
    unchanged = task.clone()
    values, penalty, components, info = optimizer.adaptive_penalties(args, space, r, 3, task)
    torch.testing.assert_close(task, unchanged, rtol=0, atol=0)
    torch.testing.assert_close(penalty, components['L1']+components['L3']+components['L2'])
    for name, ratio in (('L1', .06), ('L2', .0423*math.exp(-.6)), ('L3', .225)):
        assert info['regularizer_gradient_ratios'][name] == pytest.approx(ratio, rel=2e-6)
        assert components[name].norm().item()/task.norm().item() == pytest.approx(ratio, rel=2e-6)
        assert not components[name].requires_grad
    assert all(not value.requires_grad for value in values)


@pytest.mark.parametrize('representation', ['grid', 'sam'])
def test_zero_regularizer_or_task_gradient_has_no_artificial_update(representation):
    args = settings()
    space = space_for(args, representation)
    r = torch.stack((space.initial(), space.initial())).requires_grad_()
    _, penalty, _, info = optimizer.adaptive_penalties(args, space, r, 0, torch.ones_like(r))
    assert torch.count_nonzero(penalty) == 0
    assert set(info['regularizer_coefficients'].values()) == {0.}
    assert set(info['regularizer_gradient_ratios'].values()) == {0.}
    varied = torch.linspace(.2, .9, r.numel()).reshape_as(r).requires_grad_()
    _, penalty, _, info = optimizer.adaptive_penalties(args, space, varied, 1, torch.zeros_like(r))
    assert torch.count_nonzero(penalty) == 0
    assert set(info['regularizer_coefficients'].values()) == {0.}
    assert set(info['regularizer_gradient_ratios'].values()) == {None}
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize('representation', ['grid', 'sam'])
@pytest.mark.parametrize('value', [.2, .7, 1.])
def test_constant_masks_have_exactly_zero_spatial_gradient(representation, value):
    space = space_for(settings(), representation)
    r = torch.full_like(space.initial(), value).requires_grad_()
    spatial = space.penalties(r, 2, unit=True)[1]
    gradient, = torch.autograd.grad(spatial, r)
    assert spatial.item() == 0.
    assert torch.count_nonzero(gradient) == 0


class Objective:
    def __init__(self):
        self.calls, self.records = 0, []

    @staticmethod
    def gradient(r):
        return torch.linspace(.1, .9, r.numel()).reshape_as(r)*(r.detach()*.5+.5)

    def dual_gradient(self, r, step):
        self.calls += 1
        return self.gradient(r), dict(loss_D=1., loss_I=0., combined_loss_D=1.,
                                    combined_loss_I=0., task_loss=1.)

    def record(self, filename, info):
        json.dumps(info, allow_nan=False)
        self.records.append(info)


@pytest.mark.parametrize('representation', ['grid', 'sam'])
def test_recording_preserves_adaptive_updates_task_rng_and_calls(tmp_path, representation):
    args = settings()
    space = space_for(args, representation)
    off, on = Objective(), Objective()
    before_rng = torch.random.get_rng_state()
    result_off, branches_off = optimizer.optimize(args, space, off)
    result_on, branches_on = optimizer.optimize(args, space, on,
        diagnostics=recorder.GradientRecorder(tmp_path))
    assert off.calls == on.calls == args.iterations
    assert torch.equal(before_rng, torch.random.get_rng_state())
    torch.testing.assert_close(branches_off, branches_on, rtol=0, atol=0)
    assert result_off[1:] == result_on[1:]
    for row in on.records:
        with np.load(tmp_path/row['gradient_file']) as saved:
            expected_task = Objective.gradient(torch.from_numpy(saved['retention_before'])).numpy()
            np.testing.assert_array_equal(saved['gradient_task'], expected_task)
            np.testing.assert_allclose(saved['gradient_total'],
                expected_task+saved['gradient_regularization'], rtol=0, atol=0)
            np.testing.assert_allclose(saved['gradient_regularization'],
                saved['gradient_L1']+saved['gradient_L3']+saved['gradient_L2'], rtol=0, atol=0)
            if row['step'] > 1:
                for name in ('L1', 'L2', 'L3'):
                    # Area-preconditioned SAM updates can reach a constant mask.
                    # A zero penalty derivative must remain zero, not be forced
                    # to the requested norm ratio.
                    expected = (row['regularizer_ratio_targets'][name]
                                if row['regularizer_unit_gradient_norms'][name] > 0 else 0.)
                    assert row['regularizer_gradient_ratios'][name] == pytest.approx(
                        expected, rel=2e-6)
    # Adaptive mode replaces coefficients, so old backbone-specific fixed L's
    # cannot leak into the correction or create an extra multiplication.
    other = settings(L1=3., L2=500., L3=.001)
    _, branches_other = optimizer.optimize(other, space_for(other, representation), Objective())
    torch.testing.assert_close(branches_off, branches_other, rtol=0, atol=0)


@pytest.mark.parametrize('representation', ['grid', 'sam'])
def test_disabled_and_legacy_default_identical(representation):
    disabled, legacy = settings(adaptive_regularization=0), settings()
    del legacy.adaptive_regularization
    _, a = optimizer.optimize(disabled, space_for(disabled, representation), Objective())
    _, b = optimizer.optimize(legacy, space_for(legacy, representation), Objective())
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_routes_all_models_representations_and_matched_tf():
    sys.path[:0] = [str(ROOT/'GeoScale'), str(ROOT/'GeoRound'), str(ROOT)]
    scale = load(ROOT/'GeoScale/run.py', 'adaptive_scale_test')
    parser = load(SOURCE/'config.py', 'adaptive_native_test')
    from originals import runner, flags
    for model in runner.MODELS:
        for representation in ('grid', 'sam'):
            jobs = []
            for core in ('distance', 'tf'):
                _, args = scale.arguments(['--model', model, '--core', core, '--output_dir', '/tmp/adaptive-route',
                    '--mask_type', representation, '--adaptive_regularization', '1',
                    '--reg_ratio_L1', '.07', '--reg_ratio_L2', '.08', '--reg_ratio_L3', '.25',
                    '--normalize_token_loss', '0', '--task_weight', '1', '--gamma', '.3'])
                parameters = runner.recipe(args)['parameters']
                native = parser.arguments(flags(parameters))
                assert native.adaptive_regularization == 1
                assert [native.reg_ratio_L1, native.reg_ratio_L2, native.reg_ratio_L3] == [.07, .08, .25]
                assert native.normalize_token_loss == 0 and native.task_weight == 1
                assert native.gamma == .3 and native.mask_type == representation
                jobs.append(parameters)
            assert {k for k in jobs[0] if jobs[0][k] != jobs[1][k]} == {'core', 'weight'}
    for core in ('raw', 'llavacam', 'attnlrp', 'tam'):
        base = ['--model', 'Qwen8B', '--core', core, '--output_dir', '/tmp/adaptive-baseline']
        with pytest.raises(SystemExit):
            runner.arguments(base+['--adaptive_regularization', '1'])
        assert runner.recipe(runner.arguments(base)) == runner.recipe(runner.arguments(
            base+['--adaptive_regularization', '0', '--reg_ratio_L1', '.8']))
    for value in ('-1', 'nan', 'inf'):
        with pytest.raises(SystemExit):
            scale.arguments(['--model', 'Qwen8B', '--core', 'distance', '--output_dir', '/tmp/adaptive-invalid',
                             '--reg_ratio_L2', value])


def test_resume_cannot_silently_skip_old_fixed_results(tmp_path):
    resume = load(ROOT/'GeoToken_Weight/resume.py', 'adaptive_resume_test')
    args = settings(core='tf', mode='attribute', resume=True)
    config = tmp_path/'config.json'
    config.write_text('{}')  # Legacy fixed-coefficient results.
    with pytest.raises(ValueError, match='adaptive_regularization'):
        resume.check_probe_resume(tmp_path, args)
    args.adaptive_regularization = 0
    resume.check_probe_resume(tmp_path, args)
    args.adaptive_regularization = 1
    config.write_text(json.dumps(vars(args)))
    resume.check_probe_resume(tmp_path, args)
    args.reg_ratio_L2 *= 2
    with pytest.raises(ValueError, match='reg_ratio_L2'):
        resume.check_probe_resume(tmp_path, args)
    args.adaptive_regularization = 0
    with pytest.raises(ValueError, match='adaptive_regularization'):
        resume.check_probe_resume(tmp_path, args)
