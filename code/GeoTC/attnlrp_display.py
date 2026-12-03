"""Post-hoc input-token hiding. Never called by attribution or evaluation scoring."""

import shutil
import numpy as np
import torch


def display_source(space, directory, count):
    """Use absolute decoder-input positions, NOT answer or image-only indices."""
    with np.load(directory/'lrp_relevance.npz') as saved:
        indices = saved['image_positions']
        hidden = indices < count
        visual = saved['visual_relevance'].copy()
        visual[hidden] = 0
        info = dict(requested_hidden_input_count=count,
                    hidden_input_positions=list(range(min(count, len(saved['input_relevance'])))),
                    hidden_image_input_positions=indices[hidden].tolist(),
                    index_definition='absolute decoder-input sequence positions, zero based; not first N image patches',
                    affects_attribution=False, affects_evaluation=False,
                    full_answer_prefix=True)
        if not hidden.any():
            # Text/special input tokens are not drawn on the image in the first place.
            signed = torch.as_tensor(np.load(directory/'lrp_signed_source.npy'),
                                     device=space.x.device)[None, None]
        elif space.args.model == 'minicpmv45':
            from minicpm_maps import patch_maps, project_source
            projection = dict(attention=torch.as_tensor(saved['resampler_attention'], device=space.x.device))
            pieces = patch_maps(space.native, visual, projection)
            signed = project_source(space.native, pieces, space.image, space.x.device)
        else:
            names = sorted((k for k in saved.files if k.startswith('spatial_')),
                           key=lambda k: int(k.split('_')[-1]))
            pieces, start = [], 0
            for name in names:
                shape = saved[name].shape
                length = int(np.prod(shape))
                pieces.append(visual[start:start+length].reshape(shape))
                start += length
            if space.args.model == 'internvl35':
                from code.GeoTC.internvl_maps import project_source
                signed = project_source(space.native, pieces, space.image, space.x.device)
            elif space.args.model == 'gemma3' and hasattr(space.native, 'pan_scan_options'):
                from code.GeoTC.gemma_maps import project_source
                signed = project_source(space.native, pieces, space.image, space.x.device)
            else:
                from code.GeoTC.llava_cam import float_source
                signed = float_source(pieces, space.image, space.x.device)
    positive = signed.clamp_min(0)
    maximum = float(positive.max())
    source = positive/maximum if maximum > 0 else positive
    if space.args.mask_type != 'native':
        source = space.source_mask(space.project_cam(source))
    info['display_positive_max'] = maximum
    return source.detach(), info


def save_display_view(space, directory, count, render, overlay_name):
    """Keep the original overlay and all measured arrays; replace only the view."""
    if not count:
        return
    from geo_eval import write_json
    view = directory/'display'
    view.mkdir(exist_ok=True)
    if not (directory/'lrp_relevance.npz').exists():
        # Experimental pixel LRP has no decoder-position map to hide.
        write_json(view/'display.json', dict(requested_hidden_input_count=count,
            applied=False, reason='no decoder-input relevance for this variant',
            affects_attribution=False, affects_evaluation=False))
        return
    source, info = display_source(space, directory, count)
    np.save(view/'display_mask.npy', source.cpu().numpy()[0, 0])
    write_json(view/'display.json', info)
    render(view, source)
    shutil.copyfile(directory/'overlay.png', directory/'overlay_full.png')
    shutil.copyfile(view/overlay_name, directory/'overlay.png')
    if (directory/'heatmap.png').exists() and (view/'heatmap.png').exists():
        shutil.copyfile(directory/'heatmap.png', directory/'heatmap_full.png')
        shutil.copyfile(view/'heatmap.png', directory/'heatmap.png')
