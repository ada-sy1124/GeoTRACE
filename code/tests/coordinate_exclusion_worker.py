"""Real parser, target selection, Pearson weighting and CPU autograd; no checkpoint."""
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoToken_Weight/sources/v3'), str(ROOT/'GeoRound'), str(ROOT)]
import shared
from coordinate_output import parse_coordinate_answer
from targets import Target
from geographic_probe import ProbeEngine
from calibration import geographic_selection
from token_selection import select
from core import Objective


class Tokenizer:
    all_special_ids = [0]

    def __init__(self, pieces):
        self.pieces = ['<eos>', *pieces]

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        return ''.join(self.pieces[i] for i in ids if not (skip_special_tokens and i == 0))

    def answer(self):
        ids = list(range(1, len(self.pieces))) + [0]
        return parse_coordinate_answer(dict(text=self.decode(ids, skip_special_tokens=True),
                                            token_ids=ids, finished=True))


def check_spans():
    cases = [
        (['-23', '.', '9751', ',', ' -46', '.', '8850', '\n\n', 'The red building'], set(range(7))),
        (['Latitude: ', '52.1234', '\n', 'Longitude: ', '13.1234', '\n', 'A street'], set(range(5))),
        (['An old building at ', '52.1234, 13.1234', '.\n', '52.1234, 13.1234'], {3}),
        (['There are ', '2', ' red houses.'], set()),
        (['52.1234', ', ', '13.1234'], {0, 1, 2}),
        # A token spanning the coordinate/prose boundary cannot be split into new IDs.
        (['52.1234, ', '13.1234\nThe', ' building'], {0, 1}),
    ]
    for pieces, expected in cases:
        tokenizer = Tokenizer(pieces)
        answer = tokenizer.answer()
        kept = Target.for_attribution(tokenizer, answer)
        excluded = Target.for_attribution(tokenizer, answer, True)
        assert set(kept.positions) - set(excluded.positions) == expected
        assert excluded.tokens == kept.tokens == answer['token_ids'][:-1]
        assert set(excluded.scope.get('excluded_coordinate_positions', [])) == expected
        assert 0 not in [excluded.tokens[p] for p in excluded.positions]
        assert excluded.scope['excluded_first_n_tokens'] == 0


def main(directory):
    check_spans()
    pieces = ['-23', '.', '9751', ',', ' -46', '.', '8850', '\n\n',
              'The', ' red', ' building', ' near ', '-23.9751, -46.8850', ' is distinctive.']
    tokenizer = Tokenizer(pieces)
    reference = tokenizer.answer()
    assert reference['coordinate_position'] == 'first'
    original_ids = reference['token_ids'][:]
    n = len(pieces)
    torch.manual_seed(17)
    logits = torch.randn(n, len(tokenizer.pieces), requires_grad=True)

    class Teacher:
        processor = SimpleNamespace(tokenizer=tokenizer)

        def teacher_logits(self, image, tokens):
            assert tokens == original_ids[:-1], 'Coordinate removal must not truncate the TF prefix'
            return logits

    args = SimpleNamespace(core='geo', mode='attribute', weight=1, weight_mode='correlation',
        exclude_coordinate_tokens=0, exclude_first_n_tokens=0, normalize_token_loss=0, task_weight=1.,
        probe_answer_mode='coordinate', probe_signal='distance', geo_length_km=50.)
    channel = SimpleNamespace(snapshot=lambda: {}, initialize_reference=lambda: reference)
    space = SimpleNamespace(teacher=Teacher(), args=args, geography=channel,
                            native=SimpleNamespace(model=None), x=torch.zeros(1, 3, 2, 2))
    selected_results = []
    for excluded in (0, 1):
        args.exclude_coordinate_tokens = excluded
        engine = ProbeEngine(args, None, space, reference, directory/str(excluded), [], with_tf=True)
        assert engine.geographic_reference == reference
        assert engine.target.tokens == original_ids[:-1]
        expected = list(range(7, n)) if excluded else list(range(n))
        assert engine.target.positions == expected
        # All scored positions have positive geographic covariance. The option
        # must remove coordinates by eligibility even when they would be selected.
        q = np.array([.9, .2, .6, .4, .8, .1])
        areas = np.array([.2, .25, .2, .3, .15, .25])
        probabilities = np.tile((.1+.8*q)[:, None], (1, len(expected)))
        chosen, covariance, _, _ = geographic_selection(probabilities, q, areas)
        assert chosen.all()
        geographic = dict(positions=expected, tokens=[dict(position=p, covariance=float(c), correlation=1.)
                                                     for p, c in zip(expected, covariance)])
        selection, _ = select(args, space, reference, geographic)
        selected_results.append(selection)
        assert selection['positions'] == selection['eligible_positions'] == expected
        assert np.isclose(sum(selection['normalized_weights']), 1.)
        objective = Objective(space, reference, lambda *args: None,
                              selection['positions'], selection['weights'])
        assert torch.isclose(objective.score_weights.sum(), torch.tensor(float(len(expected))))
        logits.grad = None
        objective.logprobs(space.x, objective.target.tokens)[expected].sum().backward()
        gradient_rows = logits.grad.abs().sum(dim=-1)
        assert (gradient_rows[expected] > 0).all()
        if excluded:
            assert torch.equal(gradient_rows[:7], torch.zeros(7))
            # The repeated coordinate mentioned in the explanation stays eligible.
            assert 12 in selection['positions']
        tf_args = copy(args)
        tf_args.core, tf_args.weight = 'tf', 0
        tf_selection, _ = select(tf_args, space, reference)
        assert tf_selection['positions'] == expected
    assert reference['token_ids'] == original_ids
    assert selected_results[0]['positions'][:7] == list(range(7))
    print('First/final/missing coordinate blocks checked; full prefixes and geography preserved; '
          'excluded coordinate logits receive no direct loss gradient; distance/TF targets agree.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
