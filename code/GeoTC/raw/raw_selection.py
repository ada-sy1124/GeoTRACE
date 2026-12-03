"""Paper Eq. (6), shared across tokenizers; no lexical or numeric-ID blacklist."""

import torch


SELECTION_RULE = "paper_eq6_llr_gt1_exclude_model_special_tokens"


def paper_selection(original_logp, blur_logp, tokens, tokenizer):
    ids = torch.as_tensor(tokens, device=original_logp.device)
    special = torch.tensor(tokenizer.all_special_ids, device=ids.device, dtype=ids.dtype)
    eligible = ~torch.isin(ids, special)
    positions = torch.where((original_logp - blur_logp > 1.) & eligible)[0].tolist()
    words = [tokenizer.decode([int(ids[i])]).strip() for i in positions]
    return positions, words
