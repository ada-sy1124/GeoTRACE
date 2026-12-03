"""Lossless final-mask storage shared by attribution and evaluation."""
from pathlib import Path


def save_masks(directory, masks, source_mask):
    import numpy as np
    directory = Path(directory)
    # Keep the source map as .npy: it is also the evaluator's sample discovery key.
    np.save(directory / 'source_mask.npy', source_mask.detach().cpu().numpy()[0, 0])
    # Crop/anyres masks can be much larger. ZIP compression preserves every bit.
    np.savez_compressed(directory / 'model_masks.npz', masks=masks.detach().cpu().numpy()[:, 0])


def load_model_masks(directory):
    import numpy as np
    directory = Path(directory)
    if (directory / 'model_masks.npz').exists():
        with np.load(directory / 'model_masks.npz') as saved:
            return saved['masks']
    # Also allow explicitly evaluating an older FinalClean attribution directory.
    return np.load(directory / 'model_masks.npy')


def save_mask_view(directory, image, source_mask, *, prefix='', source='source_mask.npy'):
    """Fixed 0..1 colors: no per-image contrast stretching or mask mutation."""
    import json
    import numpy as np
    from PIL import Image
    from matplotlib import colormaps

    directory = Path(directory)
    m = source_mask.detach().float().cpu().numpy()[0, 0]
    color = colormaps['jet'](m)[..., :3]
    rgb = np.asarray(image, dtype=np.float32) / 255
    Image.fromarray(np.rint(255 * color).astype(np.uint8)).save(directory / f'{prefix}heatmap.png')
    metadata = dict(scale=[0, 1], color_map='jet; blue=0, red=1', blend=.5,
                    normalization='none; fixed color scale, no display-only minmax',
                    source=source, used_for_optimization=False,
                    role='mask used for evaluation')
    (directory / f'{prefix}visualization.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    # Save the completion overlay last. An absolute preview alone is not completion.
    Image.fromarray(np.rint(255 * (.5 * rgb + .5 * color)).astype(np.uint8)).save(
        directory / f'{prefix}overlay.png')
