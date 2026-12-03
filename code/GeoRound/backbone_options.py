"""Input geometry options for the retained native model adapters."""
EXTENDED_MODELS = ('mistral3', 'internvl35')
BASELINE_EXTENDED_MODELS = EXTENDED_MODELS
PAN_SCAN_KEYS = ('pan_and_scan_min_crop_size', 'pan_and_scan_max_num_crops',
                 'pan_and_scan_min_ratio_to_activate')
BACKBONE_KEYS = ('enable_thinking', 'min_image_tiles', 'max_image_tiles',
                 'gemma_pan_and_scan', *PAN_SCAN_KEYS)


def add_backbone_options(parser):
    parser.add_argument('--enable_thinking', type=int, choices=(0,), default=0,
                        help='Retained adapters use ordinary generation; no thinking-mode experiment')
    parser.add_argument('--min_image_tiles', type=int, help='InternVL minimum local tiles; checkpoint default if omitted')
    parser.add_argument('--max_image_tiles', type=int, help='InternVL maximum local tiles, excluding thumbnail')
    parser.add_argument('--gemma_pan_and_scan', type=int, choices=(0, 1),
                        help='Gemma3: 1=global view plus native local crops; 0=same source-canvas adapter, global only. '
                             'Omitting keeps the historical GemmaImage adapter.')
    parser.add_argument('--pan_and_scan_min_crop_size', type=int)
    parser.add_argument('--pan_and_scan_max_num_crops', type=int)
    parser.add_argument('--pan_and_scan_min_ratio_to_activate', type=float)


def backbone_values(args):
    return {key: getattr(args, key) for key in BACKBONE_KEYS if getattr(args, key, None) is not None}


def check_baseline_support(model, method):
    # All retained families have explicit model adapters for the four baselines.
    return None
