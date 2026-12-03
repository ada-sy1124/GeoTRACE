"""Native preprocessing and masks, reused without changing the model task."""

import GeoTC.shared as shared
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from GeoTC.raw.adapters import Teacher
from GeoTC.raw.hf_adapter import raw_functions
from GeoScale.prompt import GEO_PROMPT
from GeoRound.prompt_runtime import reference_token_limit
from GeoRound.blur_baseline import make as make_baseline


class Space:
    def __init__(self, args, native, image, baseline):
        self.args, self.native, self.image, self.b = args, native, image, baseline
        self.teacher = Teacher(native)
        self.x, self.resolution = self.teacher.original, self.teacher.resolution
        self.raw = raw_functions(self.x.device)


def prepare(args, loaded, path, prompt=None):
    model, processor, adapter_type = loaded
    image = Image.open(path).convert("RGB")
    native = adapter_type(model, processor, image, GEO_PROMPT if prompt is None else prompt, reference_token_limit(args))
    raw = raw_functions(native.device)
    blur = make_baseline(image, args, raw["get_kernel_size"])
    return Space(args, native, image, native.preprocess(blur))
