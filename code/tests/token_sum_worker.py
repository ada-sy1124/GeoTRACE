"""Check real TF objectives and image gradients on CPU, without a checkpoint."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import ast
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoToken_Weight/sources/v3'), str(ROOT/'GeoRound'), str(ROOT)]
import shared
# Load the unchanged RAW class without importing unused geodesic/rendering
# dependencies. The objective classes and their reductions are imported normally.
adapter_path = ROOT/'GeoToken_Weight/sources/raw/hf_adapter.py'
adapter_tree = ast.parse(adapter_path.read_text())
adapter_tree.body = [node for node in adapter_tree.body
                     if isinstance(node, ast.ClassDef) and node.name == 'RawImage']
adapter = ModuleType('hf_adapter')
adapter.torch = torch
exec(compile(adapter_tree, str(adapter_path), 'exec'), adapter.__dict__)
sys.modules['GeoToken_Weight.sources.v3.raw.hf_adapter'] = adapter
RawImage = adapter.RawImage
from core import Objective
from tf_core import PlainTF
from token_selection import select


def main():
    torch.manual_seed(19)
    ids = [1, 2, 3, 4, 5]
    selected = [0, 2, 4]
    x = torch.randn(1, 3, 2, 2, requires_grad=True)
    projection = torch.randn(len(ids), 6, x.numel()) * .2
    offset = torch.randn(len(ids), 6)

    class Teacher(RawImage):
        processor = SimpleNamespace(tokenizer=SimpleNamespace(
            all_special_ids=[0], decode=lambda tokens, **kwargs: str(tokens)))

        def teacher_logits(self, image, tokens):
            assert tokens == ids, 'Selection must retain the full answer prefix'
            return offset + torch.einsum('nvp,p->nv', projection, image.flatten())

    teacher = Teacher()
    reference = dict(token_ids=ids+[0], finished=True, text='test')
    args = SimpleNamespace(core='geo', exclude_first_n_tokens=0, exclude_coordinate_tokens=0,
                           normalize_token_loss=0, task_weight=1.)
    space = SimpleNamespace(args=args, teacher=teacher, native=SimpleNamespace(model=None), x=x)

    def value_gradient(objective):
        value = objective.logprobs(x, objective.target.tokens)[objective.target.positions].sum()
        return value, torch.autograd.grad(value, x)[0]

    def close(left, right):
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)

    raw_value = teacher.logprobs(x, ids)[selected].sum()
    raw = raw_value, torch.autograd.grad(raw_value, x)[0]
    hard = value_gradient(Objective(space, reference, None, selected))
    close(hard, raw)
    close(value_gradient(Objective(space, reference, None, selected, [1., 1., 1.])), raw)

    weighted = Objective(space, reference, None, selected, [.1, .3, .8])
    coefficients = weighted.score_weights[selected]
    torch.testing.assert_close(coefficients.mean(), torch.tensor(1.))
    weighted_value = (teacher.logprobs(x, ids)[selected] * coefficients).sum()
    expected = weighted_value, torch.autograd.grad(weighted_value, x)[0]
    close(value_gradient(weighted), expected)
    close(value_gradient(Objective(space, reference, None, selected, [1., 3., 8.])), expected)
    args.task_weight = 100.
    close(value_gradient(Objective(space, reference, None, selected, [.1, .3, .8])), expected)
    close(value_gradient(Objective(space, reference, None, selected)), raw)

    full_value = teacher.logprobs(x, ids).sum()
    close(value_gradient(PlainTF(space, reference)),
          (full_value, torch.autograd.grad(full_value, x)[0]))
    # New selection always supplies corr values and fixed W1 metadata, including
    # when stale attributes from a historical configuration are present.
    geographic = dict(positions=selected, tokens=[
        dict(position=p, correlation=w) for p, w in zip(selected, [.1, .3, .8])])
    selection, _ = select(args, space, reference, geographic)
    assert selection['positions'] == selected and selection['weights'] == [.1, .3, .8]
    assert selection['normalize_token_loss'] == 0 and selection['task_coefficient_sum'] == 3
    close(value_gradient(Objective(space, reference, None,
        selection['positions'], selection['weights'])), expected)
    empty, _ = select(args, space, reference, dict(positions=[], tokens=[]))
    assert empty['positions'] == [] and empty['weights'] == []
    args.core = 'tf'
    control, _ = select(args, space, reference)
    assert control['positions'] == list(range(len(ids))) and 'weights' not in control
    args.normalize_token_loss = 1
    # Historical metadata cannot re-enable a removed objective branch.
    close(value_gradient(Objective(space, reference, None, selected)), raw)
    close(value_gradient(Objective(space, reference, None, selected, [.1, .3, .8])), expected)
    full_value = teacher.logprobs(x, ids).sum()
    close(value_gradient(PlainTF(space, reference)),
          (full_value, torch.autograd.grad(full_value, x)[0]))
    print('RAW sum, hard/corr image gradients, mean-one weights, task_weight independence, '
          'matched plain TF and fixed W1 despite legacy metadata checked.')


if __name__ == '__main__':
    main()
