"""Unchanged full-reference TF targets and optional evaluator helper."""

from dataclasses import dataclass, field

import GeoTC.shared as shared
import torch
from GeoRound.token_prefix import answer_tokens, prefix_metadata


@dataclass
class Target:
    tokens: list
    positions: list
    scope: dict = field(default_factory=dict)

    @classmethod
    def from_answer(cls, tokenizer, answer):
        tokens = answer_tokens(answer, "paper")
        special = set(tokenizer.all_special_ids)
        while tokens and tokens[-1] in special:
            tokens.pop()
        return cls(tokens, [i for i, token in enumerate(tokens) if token not in special])

    @classmethod
    def for_attribution(cls, tokenizer, answer):
        target = cls.from_answer(tokenizer, answer)
        target.scope.update(original_token_ids=list(answer['token_ids']), **prefix_metadata(0))
        return target


def token_scores(teacher, image, target):
    logits = teacher.teacher_logits(image, target.tokens)
    ids = torch.tensor(target.tokens, device=logits.device)
    return logits.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
