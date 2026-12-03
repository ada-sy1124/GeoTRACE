"""Explicit source-code versus paper selection; neither edits saved answers."""

import torch
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[3]/"GeoRound"))
from token_prefix import answer_tokens

from code.GeoToken_Weight.sources.raw.raw_selection import paper_selection


class TokenizerView:
    """The source decodes a scalar; Gemma requires a one-element sequence."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def decode(self, token):
        return self.tokenizer.decode([int(token)])


def target_tokens(reference, policy, exclude_first_n_tokens=None):
    return answer_tokens(reference, policy, exclude_first_n_tokens)


@torch.no_grad()
def select(args, native, raw, reference, tokens, image, baseline):
    tokenizer = native.processor.tokenizer
    if args.core == 'tf':
        positions = [i for i, token in enumerate(tokens) if token not in tokenizer.all_special_ids]
        return positions, [tokenizer.decode([tokens[i]]).strip() for i in positions], 0
    if args.token_selection == 'paper':
        positions, words = paper_selection(native.logprobs(image, tokens), native.logprobs(baseline, tokens),
                                           tokens, tokenizer)
    else:
        raw['pred_probs'] = lambda a, m, p, label, pixels, sizes: native.probabilities(pixels, label[0].tolist())
        # The source's selector only passes the concatenated prompt into pred_probs.
        # Native adapters construct that same model-specific prompt internally.
        prompt = torch.empty(1, 0, dtype=torch.long, device=image.device)
        label = torch.tensor([tokens], dtype=torch.long, device=image.device)
        positions, words = raw['find_keywords'](args, native.model, prompt, label, image, baseline,
                                                None, tokenizer.decode(tokens), TokenizerView(tokenizer), False)
    eligible = [(p, word) for p, word in zip(positions, words)
                if tokens[p] not in tokenizer.all_special_ids]
    return [p for p, _ in eligible], [word for _, word in eligible], 2
