"""Output and timing only; no mask selection or optimization decisions."""

from itertools import chain
import json
import random
import time

import numpy as np
import torch

from code.GeoToken_Weight.sources.raw.geo_eval import save_rgb, write_json
from code.GeoRound.result_storage import save_masks, save_mask_view


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def model_devices(model):
    devices = {tensor.device for tensor in chain(model.parameters(), model.buffers())}
    for placement in getattr(model, 'hf_device_map', {}).values():
        if placement != 'disk':
            devices.add(torch.device('cuda', placement) if isinstance(placement, int) else torch.device(placement))
    return sorted({d.index if d.index is not None else torch.cuda.current_device()
                   for d in devices if d.type == 'cuda'})


def timestamp(devices):
    for device in devices:
        torch.cuda.synchronize(device)
    return time.perf_counter()


def save_results(directory, result, x, b, masks, source_mask, image, processor, raw, regions, size, branches=None):
    retention = result[0].detach()
    display = retention if regions is None else regions.regularization_grid(retention, size)
    np.save(directory/'control_grid.npy', (1-display).cpu().numpy()[0, 0])
    save_masks(directory, masks, source_mask)
    for name, value in (('insertion', x*masks+b*(1-masks)),
                        ('deletion', x*(1-masks)+b*masks)):
        save_rgb(directory/f'{name}.png', value, processor.image_mean, processor.image_std)
    if regions is not None:
        np.save(directory/'region_strengths.npy', (1-retention).cpu().numpy().ravel())
    if branches is not None:
        from code.GeoToken_Weight.sources.v3.dual_output import save_dual
        save_dual(directory, branches, result)
    save_mask_view(directory, image, source_mask)
