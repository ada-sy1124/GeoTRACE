"""SAM region splitting must not change uniform pixel-gradient updates."""
import importlib.util
import json
from pathlib import Path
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


optimizer = load(SOURCE/'dual_optimizer.py', 'sam_area_optimizer')
representations = load(SOURCE/'raw/representations.py', 'sam_area_representation')
sam_optimizer = load(SOURCE/'raw/sam_optimizer.py', 'sam_area_penalties')
recorder = load(SOURCE/'gradient_diagnostics.py', 'sam_area_diagnostics')
resume = load(ROOT/'GeoToken_Weight/resume.py', 'sam_area_resume')


def settings(**overrides):
    values = dict(lr=.012, iterations=5, momentum=5., size=4, ig_iter=2,
                  L1=.11, L2=.017, L3=.13, gamma=.2, model='synthetic',
                  adaptive_regularization=0)
    values.update(overrides)
    return SimpleNamespace(**values)


class Space:
    def __init__(self, args, regions, varied=False):
        self.regions, self.args, self.varied = regions, args, varied
        self.x = torch.ones(1, 1, 4, 8)
        self.b = torch.zeros_like(self.x)

    def initial(self):
        r = self.regions.initial()
        return torch.linspace(.6, .9, r.numel()).reshape_as(r) if self.varied else r*.8

    def source_mask(self, r):
        return self.regions.source_mask(r)

    def retention_pixels(self, r):
        return 1-self.source_mask(r)

    def penalties(self, r, step):
        # Exercise the production SAM L1/L2 expressions and regularization-grid
        # projection. A simple spatial term keeps this test backbone-independent.
        raw = dict(exp_decay=lambda value, t, gamma: value*np.exp(-gamma*t),
                   bilateral_tv_norm=lambda image, grid, *a, **k:
                       grid.diff(dim=-1).square().sum()+grid.diff(dim=-2).square().sum())
        return sam_optimizer.regularization(self.args, raw, self.regions, r,
                                            self.x, (8, 4), step)


class PixelObjective:
    def __init__(self, args, space):
        self.args, self.space, self.model = args, space, None
        self.target = SimpleNamespace(tokens=[1, 2], positions=[0, 1])
        self.records, self.calls = [], 0

    def integrated_gradient(self, args, model, name, image, baseline, label, up, count, **kw):
        loss = (image*up+baseline*(1-up)).mean()
        loss.backward(retain_graph=True)
        self.calls += 1
        return float(loss.detach())

    def dual_gradient(self, retention, step):
        return optimizer.task_gradient(self, retention)

    def record(self, name, info):
        json.dumps(info, allow_nan=False)
        self.records.append(info)


def make_regions(root, split):
    root.mkdir(parents=True)
    masks = np.ones((1 if not split else 3, 4, 8), dtype=bool)
    if split:
        masks[1] = False
        masks[1, :2, :2] = True
        masks[2] = False
        masks[2, 0, 0] = True
    np.savez(root/'masks.npz', masks=masks)
    return representations.SAM(root.parent, root.name+'.png', (8, 4), 'cpu')


def test_splitting_region_preserves_uniform_pixel_updates(tmp_path):
    args = settings()
    images = []
    for name, split in (('whole', False), ('split', True)):
        space = Space(args, make_regions(tmp_path/name, split))
        objective = PixelObjective(args, space)
        result, branches = optimizer.optimize(args, space, objective)
        images.append(space.source_mask(result[0]))
        # The same number of model evaluations, regardless of area correction.
        assert objective.calls == 4*args.iterations
        assert torch.all((branches > 0) & (branches < 1))
        assert all(r['mask_update_metric'] == 'region_pixel_fraction' for r in objective.records)
    # Unequal regions cover 1/32, 3/32 and 28/32 of the image. Equal pixel
    # responses should give equal strengths, even with nonzero L1/L2 penalties.
    torch.testing.assert_close(images[0], images[1], rtol=2e-6, atol=2e-7)


def test_total_gradient_corrected_once_and_trace_replays_nag(tmp_path):
    args = settings()
    space = Space(args, make_regions(tmp_path/'split', True), varied=True)
    off, on = PixelObjective(args, space), PixelObjective(args, space)
    rng = torch.random.get_rng_state()
    result_off, branches_off = optimizer.optimize(args, space, off)
    observers = {name: [] for name in ('D', 'I')}
    callbacks = {name: (lambda *values, name=name: observers[name].append(values[-1].clone()))
                 for name in observers}
    result_on, branches_on = optimizer.optimize(args, space, on, observers=callbacks,
        diagnostics=recorder.GradientRecorder(tmp_path/'diagnostics'))
    torch.testing.assert_close(branches_off, branches_on, rtol=0, atol=0)
    assert result_off[1:] == result_on[1:]
    assert on.calls == off.calls == 4*args.iterations
    assert torch.equal(rng, torch.random.get_rng_state())
    previous_cita = 0
    for step, row in enumerate(on.records):
        with np.load(tmp_path/'diagnostics'/row['gradient_file']) as trace:
            np.testing.assert_allclose(trace['gradient_total'],
                trace['gradient_task']+trace['gradient_regularization'], rtol=0, atol=0)
            for name in ('L1', 'L2', 'L3'):
                assert np.any(trace['gradient_'+name] != 0)
            np.testing.assert_allclose(trace['update_gradient'],
                trace['gradient_total']/trace['region_areas'], rtol=0, atol=0)
            cita = trace['retention_before']-args.lr*trace['update_gradient']
            proposal = cita+step/(step+args.momentum)*(cita-previous_cita)
            np.testing.assert_allclose(trace['retention_proposal'], proposal, rtol=0, atol=0)
            np.testing.assert_allclose(trace['retention_after'], proposal.clip(0, 1), rtol=0, atol=0)
            for branch, name in enumerate(('D', 'I')):
                np.testing.assert_array_equal(observers[name][step], trace['update_gradient'][branch])
            previous_cita = cita


def test_grid_keeps_legacy_updates_exactly():
    args = settings()

    class GridSpace:
        regions = None
        initial = staticmethod(lambda: torch.full((1, 1, 4, 4), .8))
        source_mask = staticmethod(lambda r: 1-r)

        def penalties(self, r, step):
            return (args.L1*(1-r).abs().mean(), args.L3*r.diff(dim=-1).square().sum(),
                    args.L2*np.exp(-args.gamma*step)*(1-r).square().sum())

    space = GridSpace()

    class GridObjective(PixelObjective):
        def dual_gradient(self, r, step):
            g = r.detach()*torch.linspace(.1, .8, r.numel()).reshape_as(r)
            return g, dict(loss_D=1., loss_I=0., combined_loss_D=1., combined_loss_I=0., task_loss=1.)

    expected = torch.stack((space.initial(), space.initial())).requires_grad_(True)
    previous_cita = torch.zeros(1)
    objective = GridObjective(args, space)
    for step in range(args.iterations):
        task, _ = objective.dual_gradient(expected, step)
        penalty, = torch.autograd.grad(sum(space.penalties(expected[0]*expected[1], step)), expected)
        with torch.no_grad():
            cita = expected-args.lr*(task+penalty)
            expected.copy_((cita+step/(step+args.momentum)*(cita-previous_cita)).clamp(0, 1))
            previous_cita = cita
    _, actual = optimizer.optimize(args, space, objective)
    torch.testing.assert_close(actual, expected.detach(), rtol=0, atol=0)


@pytest.mark.parametrize('areas', [[0., 1.], [-.1, 1.1], [float('nan'), .5],
                                  [float('inf'), .5], [.2, .3, .5]])
def test_invalid_region_geometry_fails_before_updates(areas):
    space = SimpleNamespace(regions=SimpleNamespace(areas=torch.tensor(areas)))
    with pytest.raises(ValueError, match='pixel fraction'):
        optimizer.region_update_areas(space, torch.ones(2, 1, 1, 1, 2))


@pytest.mark.parametrize('core', ['geo', 'tf'])
def test_resume_rejects_old_sam_but_allows_new_sam_and_old_grid(tmp_path, core):
    args = SimpleNamespace(resume=True, mode='attribute', core=core,
                           probe_answer_mode='coordinate', probe_max_new_tokens=64)
    config = dict(mask_type='sam', probe_answer_mode='coordinate', probe_max_new_tokens=64, normalize_token_loss=0)
    path = tmp_path/'config.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='Mask update metric changed'):
        resume.check_probe_resume(tmp_path, args, mask_update_metric='region_pixel_fraction')
    config.update(optimizer.update_metadata('sam'))
    path.write_text(json.dumps(config))
    resume.check_probe_resume(tmp_path, args, mask_update_metric='region_pixel_fraction')
    with pytest.raises(ValueError, match='Mask update metric changed'):
        resume.check_probe_resume(tmp_path, args, mask_update_metric='euclidean')
    config = dict(mask_type='grid', probe_answer_mode='coordinate', probe_max_new_tokens=64, normalize_token_loss=0)
    path.write_text(json.dumps(config))
    resume.check_probe_resume(tmp_path, args, mask_update_metric='euclidean')
    args.mode = 'area'
    # Screening-only area experiments never optimize region strengths.
    resume.check_probe_resume(tmp_path, args, mask_update_metric='region_pixel_fraction')
