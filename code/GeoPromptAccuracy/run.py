"""Compare coordinate-first and coordinate-last generation against actual locations."""
import argparse
from pathlib import Path
from runpy import run_path

from backend import MODELS, Generator, add_backbone_options, backbone_values
from protocol import (METRIC_SOURCE, DISTANCE_SOURCE, RADII_KM, distance_km, fingerprint,
                      hits, load_samples, parse_output, read_json, write_json)
from report import report
from sample_range import add_start_option, nonnegative
from blur_baseline import add_options as add_blur_options, settings as blur_settings
from format_diagnostics import describe_output


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--model_path')
    parser.add_argument('--model_cache', default='/root/autodl-tmp/model_cache')
    parser.add_argument('--dtype', choices=('bfloat16', 'float16', 'float32'))
    parser.add_argument('--device_map', default='auto')
    parser.add_argument('--attn_implementation', choices=('sdpa', 'eager', 'flash_attention_2'), default='sdpa')
    parser.add_argument('--data_path', required=True, help='JSONL/JSON/CSV; preserves this file order')
    parser.add_argument('--image_key', default='image_path')
    parser.add_argument('--image_folder', required=True)
    parser.add_argument('--ground_truth_path', help='CSV/JSONL/JSON; omitted reads lat/lng from data_path')
    parser.add_argument('--gt_image_key', default='filename')
    parser.add_argument('--lat_key', default='lat')
    parser.add_argument('--lon_key', default='lng')
    add_start_option(parser)
    parser.add_argument('--max_samples', type=nonnegative, default=30, help='Count from start_sample; 0 means all remaining')
    parser.add_argument('--prompt_order', choices=('both', 'first', 'last'), default='both')
    parser.add_argument('--image_condition', choices=('original', 'blur'), default='original',
                        help='blur uses the same full-image baseline and preprocessing as GeoScale')
    add_blur_options(parser)
    parser.add_argument('--max_new_tokens', type=int, help='Overrides MAX_NEW_TOKENS in prompt.py for both prompts')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry_run', action='store_true', help='Check sample/ground-truth matching without loading a model')
    add_backbone_options(parser)
    args = parser.parse_args(argv)
    args.model_path = args.model_path or str(Path(args.model_cache)/MODELS[args.model]['checkpoint'])
    args.dtype = args.dtype or MODELS[args.model]['dtype']
    return args


def run(args, generator_factory=Generator):
    # Read this one file explicitly; legacy adapter imports must not select it by name.
    prompts = run_path(str(Path(__file__).with_name('prompt.py')))
    limit = args.max_new_tokens if args.max_new_tokens is not None else prompts['MAX_NEW_TOKENS']
    if limit <= 0:
        raise ValueError('max_new_tokens must be positive')
    orders = ('first', 'last') if args.prompt_order == 'both' else (args.prompt_order,)
    texts = {'first': prompts['COORDINATE_FIRST_PROMPT'], 'last': prompts['COORDINATE_LAST_PROMPT']}
    samples = load_samples(args)
    print(f'{args.model}: {len(samples)} matched samples, start={args.start_sample}; '
          f'prompts={orders}, image={args.image_condition}, max_new_tokens={limit}', flush=True)
    if args.dry_run:
        for row in samples[:3]:
            print(row)
        return
    out = Path(args.output_dir)
    # Signature records real conditions, without coupling different sample shards.
    settings = dict(model=args.model, model_path=args.model_path, dtype=args.dtype,
                    device_map=args.device_map, attn_implementation=args.attn_implementation,
                    seed=args.seed, max_new_tokens=limit, **backbone_values(args))
    # Keep existing original-image cache keys unchanged.
    if args.image_condition == 'blur':
        settings.update(image_condition='blur', **blur_settings(args))
    signature = fingerprint(settings)
    stop = samples[-1]['index']+1 if samples else args.start_sample
    shard = f'{args.start_sample:05d}_{stop:05d}_{args.prompt_order}'
    if args.image_condition == 'blur':
        shard += '_blur'
    write_json(out/'runs'/f'{shard}.json', dict(settings, start_sample=args.start_sample,
        max_samples=args.max_samples, sample_count=len(samples), data_path=args.data_path,
        ground_truth_path=args.ground_truth_path, prompts={o:texts[o] for o in orders},
        run_signature=signature, image_condition=args.image_condition,
        radii_km=RADII_KM, distance='PIGEON Haversine; Earth radius 6378.137 km',
        metric_source=METRIC_SOURCE, distance_source=DISTANCE_SOURCE, decoding='greedy',
        accuracy='100 * count(valid prediction and distance < radius) / all evaluated samples',
        invalid_prediction='miss at every radius; distance=null', coordinate_order='latitude, longitude'))
    generator = None
    for sample in samples:
        for order in orders:
            key = fingerprint(dict(settings, prompt=texts[order], **sample))
            path = out/'samples'/sample['sample']/f'{order}.json'
            if args.resume and path.is_file():
                try:
                    previous = read_json(path)
                except (ValueError, OSError):
                    previous = {}
                if previous.get('cache_key') == key:
                    print(f'{sample["sample"]} {order}: resume skip', flush=True)
                    continue
                print(f'{sample["sample"]} {order}: settings/output changed; recomputing this answer', flush=True)
            if generator is None:
                generator = generator_factory(args)
                write_json(out/'runs'/f'{shard}_runtime.json', generator.runtime)
            answer, marker, seconds = generator.generate(sample['image_path'], texts[order], limit,
                                                         args.seed+sample['index'])
            parsed = parse_output(answer['text'], order, answer['finished'], marker)
            distance = distance_km(parsed['coordinate'], sample['ground_truth']) if parsed['valid'] else None
            result = dict(sample, model=args.model, model_path=args.model_path, settings=settings,
                run_signature=signature, cache_key=key, prompt_order=order, prompt=texts[order],
                prompt_sha256=fingerprint(texts[order]), max_new_tokens=limit,
                answer=answer, terminal_marker=marker, parsed=parsed, distance_km=distance,
                image_condition=args.image_condition,
                output_format=describe_output(answer['text'], order, answer['finished'], marker),
                hits=hits(distance), generation_seconds=seconds, sample_seed=args.seed+sample['index'])
            write_json(path, result)
            print(f'{sample["sample"]} {order}: pred={parsed["coordinate"]}, '
                  f'truth={sample["ground_truth"]}, d_km={distance}, {seconds:.1f}s', flush=True)
    # Each parallel shard writes its own summary. report.py merges them after the run.
    report([out], out/'summary'/shard, args.start_sample, args.max_samples, args.prompt_order)


if __name__ == '__main__':
    run(arguments())
