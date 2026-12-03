"""Compare scoped projection hooks with LXT's attention-interface rules.

Random tiny native HF decoders test rule placement and restoration without
requiring a checkpoint. This is not a real-checkpoint quality benchmark.
"""
from contextlib import contextmanager, ExitStack
import importlib
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'GeoTC'))
from attnlrp_rules import attnlrp, official_rules


@contextmanager
def direct_official_patches(model, module, backend):
    _, functions, gemma_norm = official_rules()
    with ExitStack() as stack:
        for norm in model.modules():
            if not type(norm).__name__.endswith('RMSNorm'):
                continue
            name, fn = ('_norm', gemma_norm) if hasattr(norm, '_norm') else ('forward', functions['rms_norm_forward'])
            stack.enter_context(patch.object(norm, name, MethodType(fn, norm)))
        for layer in model.layers:
            stack.enter_context(patch.object(layer.mlp, 'forward', MethodType(functions['gated_mlp_forward'], layer.mlp)))
        if backend == 'eager':
            stack.enter_context(patch.object(module, 'eager_attention_forward',
                functions['wrap_attention_forward'](module.eager_attention_forward)))
        else:
            interfaces = module.ALL_ATTENTION_FUNCTIONS
            original = interfaces[backend]
            interfaces[backend] = functions['wrap_attention_forward'](original)
            stack.callback(interfaces.__setitem__, backend, original)
        yield


@pytest.mark.parametrize('family,config_name,model_name', [
    ('qwen2', 'Qwen2Config', 'Qwen2Model'),
    ('qwen3', 'Qwen3Config', 'Qwen3Model'),
    ('gemma3', 'Gemma3TextConfig', 'Gemma3TextModel'),
    ('mistral', 'MistralConfig', 'MistralModel'),
])
@pytest.mark.parametrize('backend', ['eager', 'sdpa'])
def test_scoped_decoder_matches_official_backward(family, config_name, model_name, backend):
    import transformers
    module = importlib.import_module(f'transformers.models.{family}.modeling_{family}')
    config = getattr(transformers, config_name)(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
        attention_dropout=0., sliding_window=32)
    config._attn_implementation = backend
    torch.manual_seed(21)
    model = getattr(module, model_name)(config).eval().requires_grad_(False)
    inputs = torch.randn(1, 6, 16)
    head = torch.randn(3, 16)

    def forward_backward():
        x = inputs.clone().requires_grad_()
        y = model(inputs_embeds=x, use_cache=False).last_hidden_state
        score = (y[:, -3:]*head).sum()
        grad, = torch.autograd.grad(score, x)
        return y.detach(), grad

    original, ordinary_grad = forward_backward()
    with direct_official_patches(model, module, backend):
        expected, expected_grad = forward_backward()
    with attnlrp(model):
        actual, actual_grad = forward_backward()
    restored, restored_grad = forward_backward()
    torch.testing.assert_close(actual, original, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(restored, original, rtol=0, atol=0)
    torch.testing.assert_close(restored_grad, ordinary_grad, rtol=0, atol=0)
    assert not torch.allclose(actual_grad, ordinary_grad)
    assert all(not m._forward_hooks for m in model.modules())
