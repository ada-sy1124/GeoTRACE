"""Fixed SAM partition and scalar-mask projection into native image branches."""

import hashlib
import math
from pathlib import Path

import numpy as np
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


class SAM:
    def __init__(self, root, image_path, image_size, device):
        self.path = Path(root) / Path(image_path).stem / "masks.npz"
        with np.load(self.path) as data:
            masks = data["masks"].astype(bool)
        width, height = image_size
        if masks.ndim != 3 or masks.shape[1:] != (height, width):
            raise ValueError(f"SAM/image size mismatch: {self.path}, {masks.shape}, {image_size}")
        # Same smaller-first residual partition as GeoBaselines/regions.py.
        labels = np.full((height, width), -1, dtype=np.int32)
        sources = []
        for source in np.argsort(masks.sum(axis=(1, 2)), kind="stable"):
            residual = masks[source] & (labels == -1)
            if residual.any():
                labels[residual] = len(sources)
                sources.append(int(source))
        if (labels == -1).any():
            labels[labels == -1] = len(sources)
            sources.append(-1)
        self.labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        self.sources = sources
        self.areas = torch.bincount(self.labels.flatten(), minlength=len(sources)).float()/labels.size
        self.image_size = image_size

    def initial(self):
        return torch.ones(1, 1, 1, len(self.sources), device=self.labels.device)

    def source_mask(self, retention):
        return (1-retention.flatten())[self.labels][None, None]

    def model_mask(self, retention, image, resolution):
        return project_mask(self.source_mask(retention), image, resolution, self.image_size)

    def regularization_grid(self, retention, size):
        return F.adaptive_avg_pool2d(1-self.source_mask(retention), (size, size))

    def metadata(self):
        return dict(path=str(self.path), sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                    source_indices=self.sources, areas=self.areas.cpu().tolist(),
                    partition="smaller_first_residual_plus_background", background_source=-1,
                    task_projection="native_nearest_with_anyres_letterboxing",
                    regularization="area_and_squared_strength_on_pixels; original_BTV_on_size_grid",
                    gradient="ordinary_region_sum; no_area_preconditioning")
