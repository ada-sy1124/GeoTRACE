"""Shared CLI for optional per-image, per-step regularizer gradient balancing."""
import argparse
import math

DEFAULT_RATIOS = {'L1': .06, 'L2': .0423, 'L3': .225}


def nonnegative_finite(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('gradient ratios must be finite and nonnegative')
    return value


def add_adaptive_options(parser):
    parser.add_argument('--adaptive_regularization', type=int, choices=(0, 1), default=0,
                        help='Distance/TF only: compute L1/L2/L3 from current mask-gradient norms; '
                             '0 retains the fixed RAW coefficients')
    for name, default in DEFAULT_RATIOS.items():
        parser.add_argument('--reg_ratio_'+name, type=nonnegative_finite, default=default,
                            help=f'Adaptive {name} gradient / task gradient (default: {default}); '
                                 + ('L2 target decays by exp(-gamma * zero-based step)' if name == 'L2'
                                    else 'constant target at each step'))


def adaptive_values(args):
    return dict(adaptive_regularization=args.adaptive_regularization,
                **{'reg_ratio_'+name: getattr(args, 'reg_ratio_'+name) for name in DEFAULT_RATIOS})
