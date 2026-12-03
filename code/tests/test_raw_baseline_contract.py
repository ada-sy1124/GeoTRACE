"""Regression checks at RAW's selection, TF-prefix and IG boundaries."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'GeoToken_Weight/sources/raw'


def definitions(path, names, scope):
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if getattr(n, 'name', None) in names]
    exec(compile(tree, str(path), 'exec'), scope)
    return scope


def raw_scope():
    # Load only the adapter's AST/device helpers, avoiding unrelated model imports.
    import math
    import numpy as np
    import cv2
    import os
    scope = dict(ast=ast, Path=Path, torch=torch, F=torch.nn.functional,
                 math=math, np=np, cv2=cv2, os=os, __file__=str(RAW/'hf_adapter.py'))
    return definitions(RAW/'hf_adapter.py',
        {'DevicePlacement', 'ObserveUpdates', 'ObserveDualUpdates', 'raw_functions', 'RawImage'}, scope)


def test_raw_prefix_removed_before_both_selection_and_tf():
    spec = importlib.util.spec_from_file_location('prefix_contract', ROOT/'GeoRound/token_prefix.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = dict(token_ids=[101, 102, 103, 2], finished=True)
    # RAW's literal source slicing is [:,1:-1]; candidate keeps position zero.
    assert module.answer_tokens(reference, 'source', 1) == reference['token_ids'][1:-1]
    assert module.answer_tokens(reference, 'source', 0) == [101, 102, 103]
    selection = dict(positions=[0, 1], **module.prefix_metadata(1))
    assert module.original_selection_positions(selection, {}) == [1, 2]
    # Never mutate the saved full reference used in common evaluation.
    assert reference['token_ids'] == [101, 102, 103, 2]
    assert module.answer_tokens(dict(token_ids=[101, 102, 103], finished=False), 'source', 1) == [102, 103]


def test_native_raw_parser_keeps_original_first_token_policy():
    import argparse
    import sys
    previous = sys.path[:]
    try:
        sys.path.insert(0, str(ROOT/'GeoRound'))
        scope = definitions(RAW/'experiment.py', {'arguments'},
            dict(argparse=argparse, sys=sys, Path=Path, __file__=str(RAW/'experiment.py'), __doc__=''))
        args = scope['arguments'](['--model_path', '/model', '--data_path', '/data',
            '--image_folder', '/images', '--output_dir', '/out'])
        assert args.exclude_first_n_tokens == 1
        assert args.normalize_token_loss == 0
        import pytest
        for option, value in (('--weight', '0'), ('--weight_mode', 'correlation'),
                              ('--normalize_token_loss', '1'), ('--task_weight', '100'),
                              ('--regularizer', 'raw'), ('--regularization', 'raw')):
            with pytest.raises(SystemExit):
                scope['arguments'](['--model_path', '/model', '--data_path', '/data',
                    '--image_folder', '/images', '--output_dir', '/out', option, value])
    finally:
        sys.path[:] = previous


def test_w1_actual_objective_and_image_gradients_match_weighted_raw_sum():
    import subprocess
    import sys
    subprocess.run([sys.executable, str(ROOT/'tests/token_sum_worker.py')], cwd=ROOT, check=True)


def test_original_visual_selection_threshold_and_id_exclusions():
    scope = raw_scope()['raw_functions'](torch.device('cpu'))
    scope['pred_probs'] = lambda a, m, p, ids, pixels, sizes: pixels
    tokenizer = SimpleNamespace(decode=lambda t: str(int(t)))
    prompt = torch.tensor([[5, 6]])
    tokens = torch.tensor([[100, 101, 102, 13]])
    p = torch.tensor([.8, .8, .8, .8])
    b = p / torch.exp(torch.tensor([1.1, .9, 2., 3.]))
    found, _ = scope['find_keywords'](None, None, prompt, tokens, p, b, None, '', tokenizer)
    assert found == [0, 2]  # token 13 is excluded despite its large support drop.
    for blurred, expected in ((.39, [0]), (.4, [0]), (.41, [])):
        found, _ = scope['find_keywords'](None, None, prompt, tokens[:, :1],
            torch.tensor([.8]), torch.tensor([blurred]), None, 'word', tokenizer)
        assert found == expected


def test_adapter_integrated_gradient_matches_official_raw():
    adapter = raw_scope()
    scope = adapter['raw_functions'](torch.device('cpu'))
    # A non-linear image-dependent probability model; both paths call exactly it.
    def probabilities(pixels):
        z = pixels.float().flatten()
        weights = torch.linspace(-.4, .9, z.numel())
        return torch.sigmoid(torch.stack(((z*weights).sum(), (z.square()*.1).sum(), z.mean())))
    scope['pred_probs'] = lambda a, m, p, ids, pixels, sizes: probabilities(pixels)
    native = adapter['RawImage']()
    native.model = SimpleNamespace(dtype=torch.float16)
    native.logprobs = lambda pixels, ids: probabilities(pixels).log()
    image = torch.linspace(-1., 1., 48).reshape(1, 3, 4, 4)
    baseline = torch.full_like(image, .1)
    label = torch.tensor([[100, 101, 102]])
    prompt = torch.tensor([[4, 5]])
    for noise in (False, True):
        for original, blur in ((image, baseline), (baseline, image)):
            m1 = torch.full((1, 1, 4, 4), .6, requires_grad=True)
            m2 = m1.detach().clone().requires_grad_()
            torch.manual_seed(19)
            loss1 = scope['integrated_gradient'](None, native.model, 'llava_next',
                original, blur, label, m1, 4, noise=noise, prompt=prompt, positions=[0, 2])
            torch.manual_seed(19)
            loss2 = native.integrated_gradient(None, native.model, 'llava_next',
                original, blur, label, m2, 4, noise=noise, prompt=prompt, positions=[0, 2])
            assert abs(loss1-loss2) < 2e-6
            torch.testing.assert_close(m1.grad, m2.grad, rtol=1e-6, atol=1e-7)


def test_raw_full_updates_match_unchanged_source():
    adapter = raw_scope()
    def probabilities(pixels):
        z = pixels.float().flatten()
        return torch.sigmoid(torch.stack((z.mean()*2, z.square().mean(), -z.mean())))
    native = adapter['RawImage']()
    native.model = SimpleNamespace(dtype=torch.float16)
    native.logprobs = lambda pixels, ids: probabilities(pixels).log()
    image = torch.linspace(-1., 1., 48).reshape(1, 3, 4, 4)
    blur = torch.full_like(image, .1)
    args = SimpleNamespace(momentum=5., gamma=.2, L2=.001)
    for name in ('iGOS_p', 'iGOS_pp'):
        # Independent official function body, with device placement only.
        original = adapter['raw_functions'](torch.device('cpu'))
        tree = ast.parse((RAW/'methods.py').read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        tree = ast.fix_missing_locations(adapter['DevicePlacement']().visit(tree))
        exec(compile(tree, str(RAW/'methods.py'), 'exec'), original)
        original['pred_probs'] = lambda a, m, p, ids, pixels, sizes: probabilities(pixels)
        adapted = adapter['raw_functions'](torch.device('cpu'))
        adapted['integrated_gradient'] = native.integrated_gradient
        outputs = []
        for scope in (original, adapted):
            torch.manual_seed(11)
            outputs.append(scope[name](args, native.model, 'llava_next', torch.ones(1, 1, 2, 2),
                image, blur, torch.tensor([[100, 101, 102]]), size=2, iterations=3, ig_iter=4,
                L1=.01, L2=.001, L3=.01, lr=.1, opt='NAG', prompt=torch.tensor([[4, 5]]),
                positions=[0, 2], resolution=(4, 4)))
        torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=1e-5, atol=1e-6)
