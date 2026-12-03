"""Frozen TF token positions/weights; full prefixes and noisy IG are shared."""

import torch

from tf_core import PlainTF
from dual_optimizer import task_gradient
from targets import token_scores
from token_weighting import task_coefficient_total


class Objective(PlainTF):
    def __init__(self, space, reference, record, positions=None, weights=None):
        super().__init__(space, reference)
        self.record = record
        self.tf_forward_calls = 0
        if positions is not None:
            self.target.positions = list(positions)
        if not self.target.positions:
            raise ValueError("A TF attribution objective requires at least one scored token")
        self.score_weights = None
        if weights is not None:
            weights = torch.tensor(weights, dtype=torch.float32, device=space.x.device)
            if weights.shape != (len(self.target.positions),) or not torch.isfinite(weights).all() or not (weights > 0).all():
                raise ValueError("Weights must be finite positive values aligned with scored positions")
            self.score_weights = weights.new_zeros(len(self.target.tokens))
            total = task_coefficient_total(self.args, len(self.target.positions),
                                           reference_count=self.reference_token_count)
            self.score_weights[self.target.positions] = total*weights/weights.sum()

    def logprobs(self, image, tokens):
        if self.score_weights is None:
            return super().logprobs(image, tokens)
        scores = token_scores(self.teacher, image, self.target)
        return scores*self.score_weights.to(scores.device)

    def gradient(self, retention, step):
        gradient, info = super().gradient(retention)
        self.tf_forward_calls += info["tf_forward_calls"]
        self.record("core_trace.jsonl", dict(step=step+1, **info))
        return gradient, info

    def dual_gradient(self, retention, step):
        gradient, info = task_gradient(self, retention)
        self.tf_forward_calls += info["tf_forward_calls"]
        self.record("core_trace.jsonl", dict(step=step+1, method="iGOS++", **info))
        return gradient, info
