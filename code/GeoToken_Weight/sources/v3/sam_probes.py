"""Whole-proposal SAM unions; never use the TF mask to choose a probe."""

import hashlib
from pathlib import Path

import numpy as np


def mask_key(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


class Proposals:
    def __init__(self, root, image_path, image_size):
        self.path = Path(root)/Path(image_path).stem/"masks.npz"
        with np.load(self.path) as data:
            self.masks = data["masks"].astype(bool)
        width, height = image_size
        if self.masks.ndim != 3 or self.masks.shape[1:] != (height, width):
            raise ValueError(f"SAM/source image mismatch: {self.path}, {self.masks.shape}, {image_size}")
        self.sources = list(range(len(self.masks)))
        self.coverage = self.masks.any(axis=0)
        if not self.coverage.all():
            self.masks = np.concatenate((self.masks, (~self.coverage)[None]))
            self.sources.append(-1)

    def metadata(self):
        return dict(path=str(self.path), sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                    proposal_sources=self.sources, original_coverage=float(self.coverage.mean()),
                    proposal_areas=self.masks.mean((1, 2)).tolist(),
                    composition="union of whole original proposals; uncovered background is source -1",
                    attribution_partition="separate; final SAM optimization uses smaller-first residual partition")

    def union(self, sources):
        result = np.zeros(self.masks.shape[1:], dtype=bool)
        for source in sources:
            index = len(self.masks)-1 if source == -1 else source
            result |= self.masks[index]
        return result

    def schedule(self, rng, requests, area_mode="target"):
        order = rng.permutation(len(self.masks))
        mask = np.zeros(self.masks.shape[1:], dtype=bool)
        areas, counts = [0.], [0]
        for count, index in enumerate(order, 1):
            mask |= self.masks[index]
            area = float(mask.mean())
            if area > areas[-1]:
                areas.append(area)
                counts.append(count)
        chosen = {}
        for requested in requests:
            index = int(np.argmin(abs(np.asarray(areas)-requested)))
            chosen.setdefault(index, []).append(float(requested))
        return [dict(actual_area=areas[index], requested_areas=targets,
                     sources=[self.sources[int(i)] for i in order[:counts[index]]])
                for index, targets in sorted(chosen.items())]


def area_requests(step):
    return np.unique(np.r_[np.arange(0., 1., step), 1.])
