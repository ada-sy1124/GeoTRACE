"""InternVL native token geometry; local tiles first, global thumbnail last."""

from math import isqrt

import torch
import torch.nn.functional as F


def visual_layout(native):
    indices = (native.inputs['input_ids'][0] == native.image_token_id).nonzero().flatten().tolist()
    count = native.multimodal_model.num_image_token
    side = isqrt(count)
    shapes = [(side, side)]*native.num_tiles
    if side*side != count or len(indices) != native.num_tiles*count:
        raise ValueError('InternVL visual-token count differs from its tile geometry')
    return indices, shapes


def project_source(native, pieces, image, device):
    """Stitch local maps before resize; equal mean with the global view if present.

    Fusion matches the existing OneVision global/local convention. Resizing
    every local tile to the full image would erase its actual spatial location.
    """
    tiles = torch.stack([torch.as_tensor(p, device=device).float() for p in pieces])
    if native.multimodal_model.config.ps_version == 'v1':
        tiles = tiles.transpose(-2, -1)
    count = native.rows*native.columns
    h, w = tiles.shape[-2:]
    local = tiles[:count].reshape(native.rows, native.columns, h, w).permute(
        0, 2, 1, 3).reshape(native.rows*h, native.columns*w)
    branches = [local]
    if native.thumbnail:
        branches.append(tiles[count])
    resized = [F.interpolate(p[None, None], size=(image.height, image.width),
               mode='bilinear', align_corners=False) for p in branches]
    return torch.stack(resized).mean(0)


def geometry_info(native):
    return dict(local_grid=[native.rows, native.columns], local_tiles=native.rows*native.columns,
                thumbnail=native.thumbnail, tile_order='row-major local tiles, thumbnail last',
                pixel_shuffle_version=native.multimodal_model.config.ps_version,
                branch_fusion='stitched local map; equal mean with global thumbnail' if native.thumbnail
                              else 'stitched local map')
