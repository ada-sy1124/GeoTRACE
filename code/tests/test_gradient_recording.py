"""Diagnostic recording must preserve optimizer results and RNG/model-call counts."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'GeoToken_Weight/sources/v3'


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('shape', [(1, 1, 8, 8), (1, 1, 1, 13)])
def test_recording_preserves_updates_and_records_penalty_gradients(tmp_path, shape):
    optimizer = load('diagnostic_optimizer', 'dual_optimizer.py')
    diagnostics = load('diagnostic_recorder', 'gradient_diagnostics.py')
    args = SimpleNamespace(lr=.18, momentum=5., iterations=5, L1=.3, L2=.07, L3=.4, gamma=.2)

    class Space:
        x = torch.zeros(1)

        def initial(self):
            return torch.ones(shape)

        def source_mask(self, retention):
            return 1-retention

        def penalties(self, retention, step):
            importance = 1-retention
            return (args.L1*importance.abs().mean(),
                    args.L3*(retention[..., 1:]-retention[..., :-1]).square().mean(),
                    args.L2*np.exp(-args.gamma*step)*importance.square().sum())

    class Objective:
        def __init__(self):
            self.records = []
            self.calls = 0

        def dual_gradient(self, retention, step):
            # Nonlinear gradients with a fixed random stream and both signs.
            r = retention.detach().requires_grad_()
            loss = (torch.sin(r*3.1) * torch.randn_like(r)).sum()
            g, = torch.autograd.grad(loss, r)
            self.calls += 1
            return g, dict(loss_D=float(loss.detach()), loss_I=0., combined_loss_D=0.,
                           combined_loss_I=0., task_loss=float(loss.detach()))

        def record(self, name, value):
            self.records.append(value)
            json.dumps(value, allow_nan=False)

    torch.manual_seed(42)
    off = Objective()
    result_off, branches_off = optimizer.optimize(args, Space(), off)
    rng_off = torch.random.get_rng_state()
    torch.manual_seed(42)
    on = Objective()
    result_on, branches_on = optimizer.optimize(args, Space(), on,
        diagnostics=diagnostics.GradientRecorder(tmp_path))
    assert on.calls == off.calls == 5
    assert torch.equal(rng_off, torch.random.get_rng_state())
    torch.testing.assert_close(branches_off, branches_on, rtol=0, atol=0)
    torch.testing.assert_close(result_off[0], result_on[0], rtol=0, atol=0)
    assert result_off[1:] == result_on[1:]
    assert len(list((tmp_path/'optimization_steps').glob('*.npz'))) == 5
    for row in on.records:
        with np.load(tmp_path/row['gradient_file']) as saved:
            np.testing.assert_allclose(saved['gradient_total'],
                saved['gradient_task']+saved['gradient_regularization'], rtol=0, atol=0)
            np.testing.assert_allclose(saved['gradient_regularization'],
                saved['gradient_L1']+saved['gradient_L2']+saved['gradient_L3'], rtol=1e-6, atol=1e-7)
            r = saved['retention_before']
            m = 1-r[0]*r[1]
            factor = np.stack((r[1], r[0]))
            np.testing.assert_allclose(saved['gradient_L1'],
                -args.L1/np.prod(shape)*np.sign(m)*factor, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(saved['gradient_L2'],
                -2*args.L2*np.exp(-args.gamma*(row['step']-1))*m*factor, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(saved['importance_after'],
                1-saved['retention_after'][0]*saved['retention_after'][1], rtol=0, atol=0)
            task_rms = np.sqrt(np.mean(saved['gradient_task'].astype(float)**2))
            assert row['gradient_statistics']['task']['rms'] == pytest.approx(task_rms)
            assert row['importance_after']['mean'] == pytest.approx(float(saved['importance_after'].mean()))
    assert on.records[0]['gradient_statistics']['regularization']['norm'] == 0
    assert any(r['clipping_fraction'] > 0 for r in on.records)


def test_record_updates_reaches_geoscale_candidates_and_raw():
    import sys
    sys.path[:0] = [str(ROOT/'GeoScale'), str(ROOT/'GeoRound'), str(ROOT)]
    spec = importlib.util.spec_from_file_location('gradient_scale_run', ROOT/'GeoScale/run.py')
    scale = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scale)
    from originals import runner, flags
    parser = load('gradient_native_parser', 'config.py')
    for core in ('distance', 'tf', 'raw'):
        base = ['--model','InternVL35_8B','--core',core,'--output_dir','/tmp/gradient-route']
        _, off = scale.arguments(base)
        _, on = scale.arguments(base+['--record_updates'])
        off_job, on_job = (runner.recipe(a)['parameters'] for a in (off, on))
        assert off_job['record_updates'] is False
        assert on_job['record_updates'] is True
        assert {k for k in off_job if off_job[k] != on_job[k]} == {'record_updates'}
        if core != 'raw':
            assert parser.arguments(flags(on_job)).record_updates is True
    # This switch never changes the CAM/LRP/TAM routes.
    for core in ('llavacam', 'attnlrp', 'tam'):
        base = ['--model','InternVL35_8B','--core',core,'--output_dir','/tmp/gradient-route']
        assert runner.recipe(runner.arguments(base)) == runner.recipe(runner.arguments(base+['--record_updates']))
