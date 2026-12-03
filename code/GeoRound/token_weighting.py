"""Shared geographic weights and optional legacy TF score normalization."""

import math


def add_normalization_option(parser, default=None):
    parser.add_argument('--normalize_token_loss', type=int, choices=(0, 1), default=default,
                        help='1: task_weight times the (weighted) token mean; '
                             '0: RAW sum, with weighted coefficients averaging one; '
                             'task_weight is ignored in sum mode. Omitted keeps the entry default.')


def parse_task_weight(value):
    return float(value)


def reference_token_count(reference, tokenizer):
    special = set(tokenizer.all_special_ids)
    return sum(token not in special for token in reference['token_ids'])


def task_coefficient_total(args, count, default_normalize=1, *, reference_count=None):
    normalize = getattr(args, 'normalize_token_loss', default_normalize)
    if normalize is None:
        normalize = default_normalize
    if not normalize:
        return count
    return getattr(args, 'task_weight', 100.)


def token_loss_reduction(args, default_normalize=1):
    normalize = getattr(args, 'normalize_token_loss', default_normalize)
    if normalize is None:
        normalize = default_normalize
    if not normalize:
        return 'RAW token sum; weighted coefficients have mean one'
    return 'task_weight times token mean'

