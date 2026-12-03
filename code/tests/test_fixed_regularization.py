"""Verify fixed RAW penalties, unchanged NAG updates and diagnostics."""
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
        L1=80., L2=.1, L3=1000., gamma=.2) | overrides))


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
    space.penalties = lambda r, step: namespace['penalties'](space, r, step)
    return space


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
def test_fixed_regularizers_match_explicit_nag_and_recording(tmp_path, representation):
    args = settings(lr=.015, L1=2., L2=.01, L3=.1)
    space = space_for(args, representation)
    expected = torch.stack((space.initial(), space.initial())).requires_grad_()
    previous = torch.zeros(1)
    areas = optimizer.region_update_areas(space, expected)
    for step in range(args.iterations):
        penalty = sum(space.penalties(expected[0]*expected[1], step))
        regularizer, = torch.autograd.grad(penalty, expected)
        gradient = Objective.gradient(expected) + regularizer
        if areas is not None:
            gradient = gradient / areas
        with torch.no_grad():
            cita = expected - args.lr * gradient
            expected.copy_((cita + step/(step+args.momentum)*(cita-previous)).clamp(0,1))
            previous = cita
    plain, recorded = Objective(), Objective()
    rng = torch.random.get_rng_state()
    a, branches_a = optimizer.optimize(args, space, plain)
    b, branches_b = optimizer.optimize(args, space, recorded,
        diagnostics=recorder.GradientRecorder(tmp_path))
    assert plain.calls == recorded.calls == args.iterations
    assert torch.equal(rng, torch.random.get_rng_state())
    torch.testing.assert_close(branches_a, expected, rtol=0, atol=0)
    torch.testing.assert_close(branches_a, branches_b, rtol=0, atol=0)
    assert a[1:] == b[1:]
    assert not hasattr(optimizer, 'adaptive_penalties')
    for row in recorded.records:
        with np.load(tmp_path/row['gradient_file']) as saved:
            task = Objective.gradient(torch.from_numpy(saved['retention_before'])).numpy()
            np.testing.assert_array_equal(saved['gradient_task'], task)
            np.testing.assert_array_equal(saved['gradient_total'], task+saved['gradient_regularization'])
            np.testing.assert_allclose(saved['gradient_regularization'],
                saved['gradient_L1']+saved['gradient_L3']+saved['gradient_L2'], rtol=1e-5, atol=1e-6)
