"""Scalar-mask projection into native image branches."""

import math

import torch
import torch.nn.functional as F


def project_mask(mask, image, resolution, image_size):
    """Nearest scalar masks; OneVision local branches include native letterboxing."""
    global_mask = F.interpolate(mask, size=image.shape[-2:], mode="nearest-exact")
    if image.shape[0] == 1:
        return global_mask
    width, height = image_size
    target_width, target_height = resolution
    scale = min(target_width / width, target_height / height)
    new_width = min(math.ceil(width * scale), target_width)
    new_height = min(math.ceil(height * scale), target_height)
    resized = F.interpolate(mask, size=(new_height, new_width), mode="nearest-exact")
    left, top = (target_width-new_width)//2, (target_height-new_height)//2
    canvas = F.pad(resized, (left, target_width-new_width-left,
                            top, target_height-new_height-top))
    ph, pw = image.shape[-2:]
    patches = canvas.unfold(2, ph, ph).unfold(3, pw, pw)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 1, ph, pw)
    result = torch.cat((global_mask, patches))
    if result.shape[0] != image.shape[0]:
        raise ValueError("Mask patch layout does not match the native image branches.")
    return result
