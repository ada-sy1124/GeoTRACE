"""Native Gemma3 global/local token layout and source-coordinate projection."""
import math

import torch
import torch.nn.functional as F


def visual_layout(native):
    indices = (native.inputs['input_ids'][0] == native.model.config.image_token_index).nonzero().flatten().tolist()
    views = int(native.inputs['pixel_values'].shape[0])
    per_view = native.model.config.mm_tokens_per_image
    side = math.isqrt(per_view)
    if side*side != per_view or len(indices) != views*per_view:
        raise ValueError('Gemma image-token count does not match its native views')
    return indices, [(side, side)]*views


def view_boxes(native):
    """Ask the actual image processor to crop a coordinate field, not reimplement its crop rules."""
    if hasattr(native, '_gemma_view_boxes'):
        return native._gemma_view_boxes
    height, width = native.original.shape[-2:]
    boxes = [(0, 0, width, height)]
    options = native.pan_scan_options
    if options['do_pan_and_scan']:
        y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij')
        field = torch.stack((x, y, torch.zeros_like(x))).float()
        processor = native.processor.image_processor
        kwargs = {k: v for k, v in options.items() if k != 'do_pan_and_scan'}
        # The torch processor API uses batched crops; older HF fast processors
        # expose the same operation as pan_and_scan on one image.
        if hasattr(processor, 'pan_and_scan_batched'):
            crops = processor.pan_and_scan_batched(field[None], **kwargs)
        else:
            crops = processor.pan_and_scan(field, **kwargs)
        for crop in crops:
            crop = crop.reshape(-1, 3, *crop.shape[-2:])[0]
            boxes.append((int(crop[0, 0, 0]), int(crop[1, 0, 0]),
                          int(crop[0, -1, -1])+1, int(crop[1, -1, -1])+1))
    if len(boxes) != int(native.inputs['pixel_values'].shape[0]):
        raise ValueError('Gemma crop boxes do not match the processed views')
    native._gemma_view_boxes = boxes
    return boxes


def project_source(native, maps, image, device):
    """Place each crop at its real source location; average only views covering that pixel."""
    boxes = view_boxes(native)
    if len(maps) != len(boxes):
        raise ValueError('Gemma attribution maps do not match native crop count')
    height, width = native.original.shape[-2:]
    result = torch.zeros(1, 1, height, width, device=device)
    coverage = torch.zeros_like(result)
    for values, (x0, y0, x1, y1) in zip(maps, boxes):
        values = torch.as_tensor(values, device=device).float()[None, None]
        result[..., y0:y1, x0:x1] += F.interpolate(values, (y1-y0, x1-x0),
                                                   mode='bilinear', align_corners=False)
        coverage[..., y0:y1, x0:x1] += 1
    result = result/coverage  # The global view covers the entire source.
    if result.shape[-2:] != (image.height, image.width):
        result = F.interpolate(result, (image.height, image.width), mode='bilinear', align_corners=False)
    return result


def geometry_info(native):
    return dict(image_views=len(view_boxes(native)), source_view_boxes=view_boxes(native),
                branch_fusion='native global/local maps placed in source coordinates; pixelwise coverage mean')
