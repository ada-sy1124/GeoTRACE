"""Shared image baseline; defaults reproduce RAW's original blur exactly."""
import math

KEYS = ('blur_mode', 'blur_scale')


def add_options(parser):
    parser.add_argument('--blur_mode', choices=('gaussian',), default=None)
    parser.add_argument('--blur_scale', type=float, choices=(1.,), default=None)


def settings(value):
    return dict(blur_mode='gaussian', blur_scale=1.)


def cache_matches_baseline(value, fallback=None):
    """Read the recorded setting, rather than replacing it with today's default."""
    spec = value.get('perturbation_baseline')
    if spec is None:
        spec = value if any(k in value for k in KEYS) else (fallback or {})
    mode, scale = spec.get('blur_mode'), spec.get('blur_scale')
    return ((mode if mode is not None else 'gaussian') == 'gaussian'
            and (scale if scale is not None else 1.) == 1.)


def overrides(args):
    return {}


def make(image, args, get_kernel_size):
    import cv2
    import numpy as np
    from PIL import Image
    spec = settings(args)
    rgb = np.asarray(image.convert('RGB'))
    base = get_kernel_size(image.size)
    scale = spec['blur_scale']
    kernel = 2*max(1, round(((base-1)/2)*scale))+1
    sigma = (base-1)*scale
    return Image.fromarray(cv2.GaussianBlur(rgb, (kernel, kernel), sigmaX=sigma))
