"""Separate RAW attribution targets from full-answer/coordinate evaluation."""

from dataclasses import dataclass, field

import code.GeoToken_Weight.sources.v3.shared as shared
import torch
from code.GeoToken_Weight.coordinate_tokens import coordinate_exclusion
from token_prefix import answer_tokens, prefix_metadata


@dataclass
class Target:
    tokens: list
    positions: list
    scope: dict = field(default_factory=dict)

    @classmethod
    def from_answer(cls, tokenizer, answer, exclude_coordinate_tokens=False, *, policy="paper", exclude_first_n_tokens=None):
        tokens = answer_tokens(answer, policy, exclude_first_n_tokens)
        special = set(tokenizer.all_special_ids)
        if policy != "source":
            while tokens and tokens[-1] in special:
                tokens.pop()
        scope = (coordinate_exclusion(tokenizer, tokens, answer)
                 if exclude_coordinate_tokens and answer.get("coordinate_text") else {})
        if exclude_coordinate_tokens and not answer.get("coordinate_text"):
            scope = dict(excluded_coordinate_positions=[], coordinate_exclusion_reason="no_coordinate_segment")
        excluded = set(scope.get("excluded_coordinate_positions", []))
        return cls(tokens, [i for i, token in enumerate(tokens) if token not in special and i not in excluded], scope)

    @classmethod
    def for_attribution(cls, tokenizer, answer, exclude_coordinate_tokens=False, *, exclude_first_n_tokens=None):
        # Keep the answer beginning by default; N=1 explicitly enables RAW's leading cut.
        # Coordinate-only support and post-hoc full-prefix TF use from_answer.
        target = cls.from_answer(tokenizer, answer, exclude_coordinate_tokens, policy="source",
                                 exclude_first_n_tokens=exclude_first_n_tokens)
        target.scope.update(original_token_ids=list(answer["token_ids"]),
                            **prefix_metadata(exclude_first_n_tokens, "source"))
        return target


def token_scores(teacher, image, target):
    logits = teacher.teacher_logits(image, target.tokens)
    ids = torch.tensor(target.tokens, device=logits.device)
    return logits.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
