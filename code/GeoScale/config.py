"""The single command-line parser for attribution, evaluation and area calibration."""
import argparse
from pathlib import Path
from GeoRound.models import MODELS, OPTIMIZER_DEFAULTS
from GeoRound.backbone_options import add_backbone_options
from GeoRound.sample_range import add_start_option, add_random_option, nonnegative

FLOAT_OVERRIDES = ('lr', 'L1', 'L2', 'L3', 'momentum', 'gamma', 'probe_area', 'geo_length_km')
INT_OVERRIDES = ('size', 'iterations', 'ig_iter', 'probe_count')

def arguments(argv=None, *, area=False):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--core', choices=('distance', 'tf', 'raw', 'llavacam', 'attnlrp', 'tam'), required=not area, default='distance' if area else None)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--model_cache', default='/root/autodl-tmp/model_cache')
    p.add_argument('--model_path')
    p.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'))
    p.add_argument('--device_map', default='auto')
    p.add_argument('--attn_implementation', choices=('sdpa', 'eager', 'flash_attention_2'), default='sdpa')
    p.add_argument('--data_path', default='/root/autodl-tmp/train.jsonl')
    p.add_argument('--image_key', default='image_path')
    p.add_argument('--image_folder', default='/root/autodl-tmp/GSV/geolocation-inference-dataset/imgs_final_v1')
    p.add_argument('--sam_masks_dir', default='/root/autodl-tmp/GSV/geolocation-inference-dataset/imgs_final_v1_sam2')
    add_start_option(p)
    add_random_option(p)
    p.add_argument('--max_samples', type=nonnegative, default=30, help='Count from start_sample; 0 means all remaining')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--probe_max_new_tokens', type=int)
    p.add_argument('--eval_grid_size', type=int, default=32)
    p.add_argument('--eval_steps', type=int, default=10)
    p.add_argument('--phase', choices=('both', 'attribution', 'evaluation'), default='both')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--record_updates', action='store_true',
                   help='Save per-step mask/gradient diagnostics for distance, TF and RAW; off by default')
    p.add_argument('--reuse_selection_from', help='Distance/TF: reuse historical reference and geographic selection; skip generation/probes')
    p.add_argument('--dry_run', action='store_true')
    add_backbone_options(p)
    p.add_argument('--cam_layer', type=int, default=0, help='LLaVA-CAM decoder layer, zero based')
    p.add_argument('--cam_samples', type=int, default=50, help='Noisy CAM count; 0 means one clean CAM')
    p.add_argument('--cam_seed', type=int, help='Noise-only seed; data/reference seed stays unchanged')
    for key in FLOAT_OVERRIDES:
        p.add_argument('--'+key, type=float)
    for key in INT_OVERRIDES:
        p.add_argument('--'+key, type=int)
    p.add_argument('--exclude_coordinate_tokens', type=int, choices=(0, 1), default=0,
                   help='Exclude the parsed first/final coordinate block from geographic token selection '
                        'and distance/TF attribution scores; preserve the full TF prefix and geographic generation')
    p.add_argument('--input_dir', help='Evaluate saved attribution instead of generating masks')
    p.add_argument('--selection_from', help='Common evaluation answer and token positions')
    p.add_argument('--taus', nargs='+', type=float, default=[25., 50., 100., 200.])
    p.add_argument('--p', type=float, default=2.)
    p.add_argument('--geography_only', action='store_true', help='Rescore saved coordinates without model calls')
    p.add_argument('--num_random', type=int, default=16)
    p.add_argument('--random_grid_size', type=int, default=32)
    if area:
        p.add_argument('--probe_areas', nargs='+', type=float, required=True)
    args = p.parse_args(argv)
    preset = MODELS[args.model]
    if args.size is None and args.core in ('llavacam', 'attnlrp', 'tam'):
        args.size = 64
    for key, value in dict(OPTIMIZER_DEFAULTS, **{k: preset[k] for k in ('lr', 'L1', 'L2', 'L3', 'probe_area')},
                           probe_count=32, geo_length_km=50.).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.model_path = args.model_path or str(Path(args.model_cache) / preset['checkpoint'])
    args.dtype = args.dtype or preset['dtype']
    if area:
        if args.core != 'distance' or args.reuse_selection_from:
            p.error('Area calibration runs fresh distance probes')
        if any(not 0 < a < 1 for a in args.probe_areas):
            p.error('probe_areas must be between 0 and 1')
        args.probe_areas = sorted(set(args.probe_areas))
    if args.reuse_selection_from and args.core not in ('distance', 'tf'):
        p.error('reuse_selection_from is for distance/matched TF; native baselines retain their own targets')
    from GeoRound.prompt_runtime import reference_token_limit
    args.max_new_tokens = reference_token_limit(args)
    return args

