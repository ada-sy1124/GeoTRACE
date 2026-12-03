"""Shared image baseline; defaults reproduce RAW's original blur exactly."""
import math

KEYS = ('blur_mode', 'blur_scale')


def add_options(parser):
    parser.add_argument('--blur_mode', choices=('gaussian',), default=None)
    parser.add_argument('--blur_scale', type=float, choices=(1.,), default=None)


def settings(value):
    return dict(blur_mode='gaussian', blur_scale=1.)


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
