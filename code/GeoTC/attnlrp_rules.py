"""Scoped adapters for the pinned official LXT efficient AttnLRP rules."""

from contextlib import contextmanager, ExitStack
from functools import lru_cache
import importlib.util
from types import FunctionType, MethodType

import torch

from code.GeoTC.official import ROOT, functions


@lru_cache(maxsize=1)
def official_rules():
    path = ROOT / 'AttnLRP/lxt/efficient/rules.py'
    spec = importlib.util.spec_from_file_location('geotc_official_attnlrp_rules', path)
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    namespace = dict(torch=torch, stop_gradient=rules.stop_gradient,
                     divide_gradient=rules.divide_gradient,
                     identity_rule_implicit=rules.identity_rule_implicit)
    patches = functions('AttnLRP/lxt/efficient/patches.py',
        ('rms_norm_forward', 'gated_mlp_forward', 'wrap_attention_forward'), namespace)
    gemma = functions('AttnLRP/lxt/efficient/models/gemma3.py', ('gemma3_norm',),
                      dict(torch=torch, stop_gradient=rules.stop_gradient))
    return rules, patches, gemma['gemma3_norm']


def fp16_identity_rule(fn, value):
    """Historical GeoTC precision adapter; keep the native activation forward.

    The author's rule still computes output/(input + 1e-10) and its backward.
    Only these intermediate values are FP32 for FP16 inputs, so epsilon is not
    rounded to zero. No clipping, replacement gradient, or changed epsilon.
    """
    rules, _, _ = official_rules()
    if value.dtype != torch.float16:
        return rules.identity_rule_implicit(fn, value)
    with torch.no_grad():
        output = fn(value)
    return rules.identity_rule_implicit(
        lambda _: output.float(), value.float()).to(value.dtype)


@lru_cache(maxsize=1)
def precision_mlp_forward():
    """Reuse the author's MLP function body with the FP16 numeric adapter."""
    _, patches, _ = official_rules()
    original = patches['gated_mlp_forward']
    namespace = dict(original.__globals__, identity_rule_implicit=fp16_identity_rule)
    return FunctionType(original.__code__, namespace, original.__name__,
                        original.__defaults__, original.__closure__)


def language_decoder(model, family):
    if family == 'llava_next':
        return model.get_model()
    if family == 'gemma3':
        language = model.language_model if hasattr(model, 'language_model') else model.model.language_model
        return language.model if hasattr(language, 'model') else language
    return model.model.language_model if hasattr(model.model, 'language_model') else model.model


def _bind(stack, module, name, function):
    owned, previous = name in vars(module), getattr(module, name)
    setattr(module, name, MethodType(function, module))
    def restore():
        if owned:
            setattr(module, name, previous)
        else:
            delattr(module, name)
    stack.callback(restore)


def _forward_name(module):
    # Accelerate owns forward on dispatched modules; keep its device/offload hook.
    return '_old_forward' if hasattr(module, '_hf_hook') else 'forward'


@contextmanager
def attnlrp(decoder):
    """Forward-identical LXT rules, limited to this decoder and this backward."""
    rules, patches, gemma_norm = official_rules()
    info = dict(attention_layers=0, gated_mlps=0, rms_norms=0)
    with ExitStack() as stack:
        roots = list(decoder.layers) + [decoder.norm]
        norms = {id(m): m for root in roots for m in root.modules()
                 if type(m).__name__.endswith('RMSNorm')}
        for module in norms.values():
            if hasattr(module, '_norm'):
                _bind(stack, module, '_norm', gemma_norm)
            elif hasattr(module, 'variance_epsilon'):
                _bind(stack, module, _forward_name(module), patches['rms_norm_forward'])
            else:
                raise TypeError(f'Unsupported RMSNorm: {type(module).__name__}')
            info['rms_norms'] += 1
        for layer in decoder.layers:
            # Independent projections: scalar factors commute with reshape,
            # RMSNorm and RoPE (LXT's Q/4, K/4, V/2 rule).
            for name, factor in (('q_proj', 4), ('k_proj', 4), ('v_proj', 2)):
                projection = getattr(layer.self_attn, name)
                def scale(module, inputs, output, factor=factor):
                    return rules.divide_gradient(output, factor)
                stack.callback(projection.register_forward_hook(scale).remove)
            info['attention_layers'] += 1
            _bind(stack, layer.mlp, _forward_name(layer.mlp), precision_mlp_forward())
            info['gated_mlps'] += 1
        if not info['rms_norms'] or not info['attention_layers']:
            raise ValueError('AttnLRP requires a supported decoder; ordinary gradients are not a fallback')
        yield info


@contextmanager
def capture_inputs(decoder):
    """Read relevance at projected visual tokens, including Qwen3 DeepStack."""
    captured = {}
    def capture(module, args, kwargs):
        if captured:
            raise RuntimeError('Expected one teacher-forced decoder call')
        value = kwargs.get('inputs_embeds')
        if value is None:
            raise ValueError('Expected native multimodal inputs_embeds at the language decoder')
        captured['embeddings'] = value.detach().requires_grad_(True)
        kwargs = dict(kwargs, inputs_embeds=captured['embeddings'])
        captured['deepstack'] = []
        if kwargs.get('deepstack_visual_embeds') is not None:
            captured['deepstack'] = [v.detach().requires_grad_(True)
                                     for v in kwargs['deepstack_visual_embeds']]
            captured['visual_pos_masks'] = kwargs['visual_pos_masks'].detach()
            kwargs['deepstack_visual_embeds'] = captured['deepstack']
        return args, kwargs
    handle = decoder.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        yield captured
    finally:
        handle.remove()
