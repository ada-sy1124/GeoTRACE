"""Unchanged full-reference TF targets and optional evaluator helper."""

from dataclasses import dataclass, field

import code.GeoTC.shared as shared
import torch
from raw_selection import paper_selection
from selection import target_tokens
from token_prefix import prefix_count, prefix_metadata


@dataclass
class Target:
    tokens: list
    positions: list
    scope: dict = field(default_factory=dict)

    @classmethod
    def from_answer(cls, tokenizer, answer):
        tokens = target_tokens(answer, "paper")
        special = set(tokenizer.all_special_ids)
        while tokens and tokens[-1] in special:
            tokens.pop()
        return cls(tokens, [i for i, token in enumerate(tokens) if token not in special])

    @classmethod
    def for_attribution(cls, tokenizer, answer, *, exclude_first_n_tokens=None, method=None):
        target = cls.from_answer(tokenizer, answer)
        # AttnLRP's leading-token option is display-only, like the author example.
        count = 0 if method == 'attnlrp' else prefix_count(exclude_first_n_tokens, 0)
        tokens = target.tokens[count:]
        positions = [i-count for i in target.positions if i >= count]
        scope = dict(original_token_ids=list(answer["token_ids"]),
                     **prefix_metadata(count, "paper"))
        return cls(tokens, positions, scope)


def token_scores(teacher, image, target):
    logits = teacher.teacher_logits(image, target.tokens)
    ids = torch.tensor(target.tokens, device=logits.device)
    return logits.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)


@torch.no_grad()
def select_visual_tokens(teacher, target, image, baseline):
    original, blurred = token_scores(teacher, image, target), token_scores(teacher, baseline, target)
    positions, words = paper_selection(original, blurred, target.tokens, teacher.processor.tokenizer)
    return dict(positions=positions, words=words, target_token_ids=target.tokens,
                original_logp=original.cpu().tolist(), blur_logp=blurred.cpu().tolist(),
                log_probability_gain=(original-blurred).cpu().tolist(), selection_forward_calls=2)
