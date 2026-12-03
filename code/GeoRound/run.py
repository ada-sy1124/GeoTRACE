"""Launch one final algorithm or baseline; evaluation is owned by GeoScale."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from recipes import WORKSPACE, MODELS, PROJECTS, baseline_recipe, candidate_recipe, constant, flags
from backbone_options import EXTENDED_MODELS, add_backbone_options, backbone_values
from sample_range import add_start_option, add_random_option, nonnegative
from prompt_runtime import reference_token_limit
from token_weighting import add_normalization_option
from regularization_options import add_adaptive_options, adaptive_values

FLOAT_OVERRIDES = ('lr', 'L1', 'L2', 'L3', 'momentum', 'gamma', 'probe_area', 'geo_length_km', 'task_weight')
INT_OVERRIDES = ('size', 'iterations', 'ig_iter', 'probe_count')
RAW_OVERRIDES = ('size', 'iterations', 'ig_iter', 'lr', 'momentum', 'L1', 'L2', 'L3', 'gamma')


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--core', choices=('distance', 'tf', 'raw', 'llavacam', 'attnlrp', 'tam'), required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--method', choices=('iGOS+', 'iGOS++'), default='iGOS+')
    p.add_argument('--weight', type=int, choices=(0, 1), default=None,
                   help='Distance: 0 hard selection, 1 corr (default); TF and native baselines ignore this option')
    add_normalization_option(p, default=1)
    add_adaptive_options(p)
    p.add_argument('--regularizer', '--regularization', choices=('raw',), default='raw')
    p.add_argument('--mask_type', choices=('grid', 'sam'), default='grid',
                   help='Distance/TF SAM updates divide total gradients by region pixel fraction; grid is unchanged')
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
    # These explicit fixed choices keep the familiar command readable.
    p.add_argument('--probe_mask_type', choices=('sam',), default='sam')
    p.add_argument('--probe_area_mode', choices=('target',), default='target')
    p.add_argument('--probe_sides', choices=('deletion',), default='deletion')
    p.add_argument('--exclude_first_n_tokens', type=int, choices=(0,), default=0,
                   help='Distance/TF keep the answer beginning; RAW independently retains its native first-token removal')
    p.add_argument('--exclude_coordinate_tokens', type=int, choices=(0, 1), default=0,
                   help='Exclude the parsed first/final coordinate block from geographic token selection '
                        'and distance/TF attribution scores; preserve the full TF prefix and geographic generation')
    args = p.parse_args(argv)
    if args.reuse_selection_from and args.core not in ('distance', 'tf'):
        p.error('reuse_selection_from is for distance/matched TF; native baselines retain their own targets')
    if args.adaptive_regularization and args.core not in ('distance', 'tf'):
        p.error('adaptive_regularization is supported by distance and matched TF, not native baselines')
    if args.adaptive_regularization and args.gamma is not None and args.gamma < 0:
        p.error('adaptive regularization requires gamma >= 0')
    return args


def recipe(args):
    model = MODELS[args.model]
    common = dict(data_path=str(Path(args.data_path).resolve()), image_folder=str(Path(args.image_folder).resolve()),
        image_key=args.image_key, sam_masks_dir=str(Path(args.sam_masks_dir).resolve()),
        device_map=args.device_map, attn_implementation=args.attn_implementation, seed=args.seed,
        start_sample=args.start_sample, max_samples=args.max_samples, random_samples=args.random_samples,
        max_new_tokens=reference_token_limit(args), eval_grid_size=args.eval_grid_size, eval_steps=args.eval_steps)
    if model['model'] in EXTENDED_MODELS or (model['model'] == 'gemma3' and args.gemma_pan_and_scan is not None):
        common.update(backbone_values(args))
    if args.core in ('distance', 'tf'):
        job = candidate_recipe(args, common)
        parameters = job['parameters']
        weight = (1 if args.weight is None else args.weight) if args.core == 'distance' else 0
        parameters.update(method='iGOS++', weight=weight, weight_mode='correlation',
            probe_sides='deletion', probe_area_mode='target', exclude_first_n_tokens=0,
            exclude_coordinate_tokens=args.exclude_coordinate_tokens,
            normalize_token_loss=args.normalize_token_loss)
        parameters.update(adaptive_values(args))
        if args.reuse_selection_from:
            parameters['reuse_selection_from'] = str(Path(args.reuse_selection_from).expanduser().resolve())
        for key in (*FLOAT_OVERRIDES, *INT_OVERRIDES):
            if getattr(args, key) is not None:
                parameters[key] = getattr(args, key)
    else:
        job = baseline_recipe(args, common, Path(args.output_dir).resolve()/'natural_prompt.txt')
        parameters = job['parameters']
        # RAW's source slices generated IDs before visual selection and TF.
        # Retaining the first answer token in our core must not override RAW.
        parameters.update(exclude_first_n_tokens=(1 if args.core == 'raw' else 0))
        if args.core == 'llavacam':
            parameters.update(cam_layer=args.cam_layer, cam_samples=args.cam_samples, cam_seed=args.cam_seed)
        if args.core == 'raw':
            for key in RAW_OVERRIDES:
                if getattr(args, key) is not None:
                    parameters[key] = getattr(args, key)
    if args.probe_max_new_tokens is not None and args.core in ('distance', 'tf'):
        parameters['probe_max_new_tokens'] = args.probe_max_new_tokens
    if args.core in ('distance', 'tf', 'raw'):
        parameters['record_updates'] = args.record_updates
    parameters['output_dir'] = str(Path(args.output_dir).resolve())
    if args.model_path:
        parameters['model_path'] = args.model_path
    if args.dtype:
        parameters['dtype'] = args.dtype
    return job


def main(argv=None):
    args = arguments(argv)
    job = recipe(args)
    if 'prompt_file' in job['parameters'] and not args.dry_run:
        path = Path(job['parameters']['prompt_file'])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(constant(WORKSPACE/'GeoScale/prompt.py', 'GEO_PROMPT'), encoding='utf-8')
    command = [sys.executable, '-u', str(WORKSPACE/job['entry']), *flags(job['parameters'])]
    if args.resume:
        command.append('--resume')
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=WORKSPACE, check=True)


if __name__ == '__main__':
    main()
