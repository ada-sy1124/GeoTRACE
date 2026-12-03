"""One parser dispatches all retained cores without CLI forwarding."""
from pathlib import Path
from types import ModuleType
import sys
import pytest
from GeoScale.config import arguments
from GeoScale.run import attribute
from GeoRound.models import MODELS, OPTIMIZER_KEYS

@pytest.mark.parametrize('model', MODELS)
def test_dispatch_defaults_and_overrides(model, monkeypatch):
    calls = []
    modules = ('GeoToken_Weight.sources.v3.main', 'GeoToken_Weight.sources.raw.experiment', 'GeoTC.main')
    for name in modules:
        module = ModuleType(name)
        module.run = lambda args, name=name: calls.append((name, args))
        monkeypatch.setitem(sys.modules, name, module)
    values = []
    for core in ('distance', 'tf', 'raw', 'llavacam', 'attnlrp', 'tam'):
        args = arguments(['--model', model, '--core', core, '--output_dir', '/tmp/run',
                          '--lr', '.031', '--size', '64', '--iterations', '10',
                          '--start_sample', '17', '--max_samples', '3', '--record_updates'])
        attribute(args, Path('/tmp/run/attribution'))
        entry, native = calls[-1]
        assert native.model == MODELS[model]['model']
        assert native.lr == .031 and native.size == 64 and native.iterations == 10
        assert native.start_sample == 17 and native.max_samples == 3
        assert native.record_updates
        expected = modules[0 if core in ('distance', 'tf') else 1 if core == 'raw' else 2]
        assert entry == expected
        if core in ('distance', 'tf', 'raw'):
            values.append({k: getattr(native, k) for k in OPTIMIZER_KEYS})
        if core in ('distance', 'tf'):
            assert native.core == ('geo' if core == 'distance' else 'tf')
            assert native.mode == 'attribute' and native.probe_areas is None
        else:
            assert native.core == core
    assert values[0] == values[1] == values[2]


def test_area_dispatch_and_model_geometry(monkeypatch):
    calls = []
    module = ModuleType('GeoToken_Weight.sources.v3.main')
    module.run = lambda args: calls.append(args)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    args = arguments(['--model', 'Gemma12B', '--output_dir', '/tmp/area',
                      '--probe_areas', '.15', '.2', '--random_samples', '50',
                      '--gemma_pan_and_scan', '1', '--pan_and_scan_max_num_crops', '2'], area=True)
    attribute(args, Path('/tmp/area'), area=True)
    native = calls[0]
    assert native.mode == 'area' and native.core == 'geo'
    assert native.probe_areas == [.15, .2] and native.probe_count == 32
    assert native.random_samples == 50
    assert native.gemma_pan_and_scan == 1 and native.pan_and_scan_max_num_crops == 2


def test_no_fixed_switches_in_cli():
    base = ['--model','Qwen8B','--core','distance','--output_dir','/tmp/run']
    for key,value in [('method','iGOS++'),('mask_type','grid'),('probe_sides','deletion'),
                      ('probe_area_mode','target'),('probe_mask_type','sam'),
                      ('exclude_first_n_tokens','0'),('regularizer','raw'),('task_weight','1')]:
        with pytest.raises(SystemExit):
            arguments(base + ['--'+key,value])
