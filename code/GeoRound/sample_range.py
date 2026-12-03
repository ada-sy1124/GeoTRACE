"""Shared sequential or seeded random selection, preserving original row IDs."""

import argparse
from pathlib import Path
import random


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('sample indices/counts must be nonnegative')
    return number


def add_start_option(parser, default=0):
    parser.add_argument('--start_sample', type=nonnegative, default=default,
                        help='Zero-based starting data row; max_samples is the count from this row. '
                             'Original sample IDs and per-sample seeds are preserved.')


def add_random_option(parser):
    parser.add_argument('--random_samples', type=nonnegative, default=0,
                        help='Draw N distinct rows from the entire data_path using seed. '
                             'Overrides start_sample/max_samples; 0 keeps sequential selection. '
                             'If N exceeds the dataset size, use all rows.')


def indices(total, options):
    count = getattr(options, 'random_samples', 0)
    if count:
        order = list(range(total))
        # Private RNG: sampling must not change model/probe randomness. A fixed
        # permutation also makes a smaller draw a subset of every larger draw.
        random.Random(options.seed).shuffle(order)
        return sorted(order[:count])
    start = getattr(options, 'start_sample', 0)
    stop = min(total, start+options.max_samples) if options.max_samples else total
    return range(start, stop)


def samples(data, options):
    return ((index, data[index]) for index in indices(len(data), options))


def sampling_metadata(options):
    """Use the input population, never the set of already completed masks."""
    if not getattr(options, 'random_samples', 0):
        return {}
    with Path(options.data_path).open(encoding='utf-8') as handle:
        total = sum(bool(line.strip()) for line in handle)
    return dict(random_samples=options.random_samples, sample_seed=options.seed,
                dataset_size=total, sample_indices=indices(total, options))


def selection_description(options, metadata):
    if metadata.get('random_samples', 0):
        return (f"{len(metadata['sample_indices'])} random samples from {metadata['dataset_size']} rows "
                f"(requested={metadata['random_samples']}, seed={metadata['sample_seed']})")
    return description(getattr(options, 'start_sample', 0), options.max_samples)


def includes(index, start=0, count=0):
    return index >= start and (not count or index < start+count)


def description(start, count):
    return f'indices [{start}, {start+count}) ({count} samples)' if count else f'indices [{start}, end)'
