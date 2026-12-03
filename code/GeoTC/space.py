"""Native preprocessing and masks, reused without changing the model task."""

import code.GeoTC.shared as shared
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
        self.args, self.native, self.image, self.b, self.regions = args, native, image, baseline, regions
        self.teacher = Teacher(native)
        self.x, self.resolution = self.teacher.original, self.teacher.resolution
        self.raw = raw_functions(self.x.device)

    def initial(self):
        return (self.regions.initial() if self.regions is not None else
                torch.ones(1, 1, self.args.size, self.args.size, device=self.x.device))

    def retention_pixels(self, retention):
        if self.regions is not None:
            return 1-self.regions.model_mask(retention, self.x, self.resolution)
        return self.raw["upscale"](retention, self.x, self.resolution)

    def source_mask(self, retention):
        if self.regions is not None:
            return self.regions.source_mask(retention)
        return F.interpolate(1-retention, size=(self.image.height, self.image.width),
                             mode="bilinear", align_corners=True)

    def penalties(self, retention, step):
        a = self.args
        if self.regions is not None:
            return sam_regularization(a, self.raw, self.regions, retention, self.x, self.resolution, step)
        return (a.L1*(1-retention).abs().mean(),
                a.L3*self.raw["bilateral_tv_norm"](self.x, retention, self.resolution, tv_beta=2, sigma=.01).sum(),
                self.raw["exp_decay"](a.L2, step, a.gamma)*(1-retention).square().sum())

    def project_cam(self, source):
        """Map a fixed normalized CAM to control values; never optimize or renormalize."""
        if self.regions is None:
            importance = F.adaptive_avg_pool2d(source, (self.args.size, self.args.size))
        else:
            labels = self.regions.labels.flatten()
            sums = source.new_zeros(len(self.regions.areas)).index_add(0, labels, source.flatten())
            importance = (sums/torch.bincount(labels)).reshape(1, 1, 1, -1)
        return 1-importance


def prepare(args, loaded, path, prompt=None):
    model, processor, adapter_type = loaded
    image = Image.open(path).convert("RGB")
    native = adapter_type(model, processor, image, GEO_PROMPT if prompt is None else prompt, reference_token_limit(args))
    raw = raw_functions(native.device)
    blur = make_baseline(image, args, raw["get_kernel_size"])
    regions = SAM(args.sam_masks_dir, path, image.size, native.device) if args.mask_type == "sam" else None
    return Space(args, native, image, native.preprocess(blur), regions)
