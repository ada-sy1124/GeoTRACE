"""Unchanged native grid/SAM construction and separate regularization."""
import code.GeoToken_Weight.sources.v3.shared as shared
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from adapters import Teacher
from hf_adapter import raw_functions
from prompt import GEO_PROMPT
from code.GeoRound.prompt_runtime import reference_token_limit
from representations import SAM
from sam_optimizer import regularization as sam_regularization
from blur_baseline import make as make_baseline

class Space:

    def __init__(self, args, native, image, baseline, regions=None):
        self.args, self.native, self.image, self.b, self.regions = (args, native, image, baseline, regions)
        self.teacher = Teacher(native)
        self.x, self.resolution = (self.teacher.original, self.teacher.resolution)
        self.raw = raw_functions(self.x.device)

    def initial(self):
        return self.regions.initial() if self.regions is not None else torch.ones(1, 1, self.args.size, self.args.size, device=self.x.device)

    def retention_pixels(self, retention):
        if self.regions is not None:
            return 1 - self.regions.model_mask(retention, self.x, self.resolution)
        return self.raw['upscale'](retention, self.x, self.resolution)

    def source_mask(self, retention):
        if self.regions is not None:
            return self.regions.source_mask(retention)
        return F.interpolate(1 - retention, size=(self.image.height, self.image.width), mode='bilinear', align_corners=True)

    def penalties(self, retention, step):
        a = self.args
        raw = self.raw
        if self.regions is not None:
            terms = sam_regularization(a, raw, self.regions, retention, self.x, self.resolution, step)
        else:
            terms = (a.L1 * (1 - retention).abs().mean(), a.L3 * raw['bilateral_tv_norm'](self.x, retention, self.resolution, tv_beta=2, sigma=0.01).sum(), raw['exp_decay'](a.L2, step, a.gamma) * (1 - retention).square().sum())
        return terms

def prepare(args, loaded, path, prompt=None):
    model, processor, adapter_type = loaded
    image = Image.open(path).convert('RGB')
    native = adapter_type(model, processor, image, GEO_PROMPT if prompt is None else prompt, reference_token_limit(args))
    raw = raw_functions(native.device)
    blur = make_baseline(image, args, raw['get_kernel_size'])
    regions = None
    if args.mask_type == 'sam':
        regions = SAM(args.sam_masks_dir, path, image.size, native.device)
    return Space(args, native, image, native.preprocess(blur), regions)
