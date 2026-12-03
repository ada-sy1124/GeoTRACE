"""Attribution first, shared post-hoc evaluation second; no score-based selection."""
from code.GeoTC.config import arguments

def run(args):
    import hashlib
    import json
    from pathlib import Path
    import shutil
    import time
    import code.GeoTC.shared as shared
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from adapters import image_processor_config, load
    from geo_eval import mask_statistics, save_rgb, write_json
    from code.GeoTC.output import save_absolute
    from prompt import GEO_PROMPT, COORDINATE_PROMPT
    if getattr(args, 'prompt_file', None):
        GEO_PROMPT = Path(args.prompt_file).read_text(encoding='utf-8')
    from raw_evaluation import control_grid
    from records import model_devices, save_results, seed_all, timestamp
    from raw_evaluation import write_summary
    from representations import project_mask
    from code.GeoTC.space import prepare
    from code.GeoTC.targets import Target
    from sample_range import samples
    root = Path(args.output_dir)
    args.data_sha256 = hashlib.sha256(Path(args.data_path).read_bytes()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'config.json').exists():
        if not args.resume:
            raise FileExistsError(f'{root} exists; use --resume or a new output directory')
        old = json.loads((root / 'config.json').read_text())
        from recipes import checkpoint_name
        if old.get('model_path') and checkpoint_name(old['model_path']) != checkpoint_name(args.model_path):
            raise ValueError('Resume checkpoint differs; use a distinct experiment directory')
        old['exclude_first_n_tokens'] = old.get('exclude_first_n_tokens') or 0
        old.setdefault('data_sha256', args.data_sha256)
        ignored = {'resume', 'start_sample', 'max_samples', 'random_samples', 'model_path', 'output_dir', 'device_map', 'prompt_file', 'data_path', 'image_folder', 'sam_masks_dir'}
        defaults = {'attribution_only': False, 'prompt_file': None}
        changed = [k for k, v in vars(args).items() if k not in ignored and old.get(k, defaults.get(k)) != v]
        if changed:
            raise ValueError(f'Resume settings differ: {changed}; use a distinct experiment directory')
        if old.get('prompt') != GEO_PROMPT:
            raise ValueError('Resume prompt differs; use a distinct experiment directory')
    seed_all(args.seed)
    startup = time.perf_counter()
    loaded = load(args)
    model, processor, _ = loaded
    devices = model_devices(model)
    loaded_at = timestamp(devices)
    files = sorted(shared.ROOT.glob('*.py')) + sorted(shared.RAW_ROOT.rglob('*.py'))
    if args.method == 'tam':
        files += [shared.ROOT / 'upstream/TAM/tam.py', shared.ROOT / 'upstream/TAM/demo.py']
    if args.method == 'attnlrp':
        files += [shared.ROOT / 'upstream/AttnLRP' / name for name in ('lxt/efficient/rules.py', 'lxt/efficient/patches.py', 'lxt/efficient/models/gemma3.py')]
    if args.method == 'llavacam':
        files += [shared.ROOT / 'upstream/EAGLE/llavacam.py']
    write_json(root / 'config.json', dict(vars(args), prompt=GEO_PROMPT, torch_version=torch.__version__, transformers_version=transformers.__version__, cuda_version=torch.version.cuda, opencv_version=cv2.__version__, image_processor=image_processor_config(processor.image_processor), attribution='public attribution core with model/task adapters; no added regularizers', comparison='public baselines; TF is a separate optional control, not a baseline-core replacement', source_manifest=json.loads((shared.ROOT / 'SOURCES.json').read_text()), evaluation='Post-hoc GeoScale evaluation; authoritative protocol and token set are saved in experiment.json and evaluation/*/targets.json', source_hashes={str(p.relative_to(shared.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    write_json(root / 'run_timing.json', dict(model_load_seconds=loaded_at - startup))
    with Path(args.data_path).open() as handle:
        data = [json.loads(line) for line in handle if line.strip()]
    rows = []
    for index, sample in samples(data, args):
        seed_all(args.seed + index)
        path = Path(args.image_folder) / sample[args.image_key]
        directory = root / f'{index:05d}_{path.stem}'
        if args.resume and (directory / 'overlay.png').exists():
            rows.append(json.loads((directory / 'metrics.json').read_text()))
            print(f'{directory.name}: completed overlay; skip', flush=True)
            continue
        if args.resume and (directory / 'metrics.json').exists():
            previous = json.loads((directory / 'metrics.json').read_text())
            if previous.get('status') in ('invalid_reference', 'undefined_attribution'):
                rows.append(previous)
                print(f"{directory.name}: recorded {previous['status']}; skip", flush=True)
                continue
        directory.mkdir(parents=True, exist_ok=True)
        started = timestamp(devices)
        space = prepare(args, loaded, path, prompt=GEO_PROMPT)
        space.sample_index = index
        native, teacher, x, b = (space.native, space.teacher, space.x, space.b)
        print(f'{directory.name}: reference; method={args.method}; representation={args.mask_type}', flush=True)
        reference, _ = native.generate(x)
        reference = dict(reference, coordinate_valid=reference['valid'], valid=bool(reference['finished'] and Target.for_attribution(processor.tokenizer, reference, exclude_first_n_tokens=getattr(args, 'exclude_first_n_tokens', None), method=args.method).positions))
        write_json(directory / 'reference.json', dict(reference, prompt=GEO_PROMPT, image_path=str(path)))
        row = dict(sample_id=sample.get('id', directory.name), image_path=str(path), core=args.method, mask_type=args.mask_type, reference_valid=reference['valid'])
        if not reference['valid']:
            row.update(status='invalid_reference', valid=False, total_seconds=timestamp(devices) - started)
            write_json(directory / 'metrics.json', row)
            rows.append(row)
            write_summary(root, rows)
            print(f'{directory.name}: invalid reference; skip', flush=True)
            continue
        target = Target.for_attribution(processor.tokenizer, reference, exclude_first_n_tokens=getattr(args, 'exclude_first_n_tokens', None), method=args.method)
        write_json(directory / 'attribution_target.json', dict(token_ids=target.tokens,
            positions=target.positions, text=reference['text'],
            task_adaptation='full-answer aggregation; no geographic filtering', **target.scope))
        if space.regions is not None:
            write_json(directory / 'regions.json', space.regions.metadata())
            np.save(directory / 'region_labels.npy', space.regions.labels.cpu().numpy())
        prepared = timestamp(devices)

        def record(name, value):
            with (directory / name).open('a') as handle:
                handle.write(json.dumps(value, allow_nan=False) + '\n')
        if args.method == 'attnlrp':
            from code.GeoTC.attnlrp import attribute
        elif args.method == 'tam':
            from code.GeoTC.tam_method import attribute
        else:
            from code.GeoTC.llava_cam import attribute
        source, info = attribute(space, target, directory)
        if args.mask_type != 'native':
            projected = space.project_cam(source)
            source = space.source_mask(projected)
            info['representation_adaptation'] = 'mean map projection only; no SAM/grid optimization of public LRP/CAM/TAM'
        if args.method == 'tam':
            from code.GeoTC.tam_method import finalize_mask
            source = finalize_mask(source, info)
        masks = project_mask(source, x, space.resolution, space.image.size)
        retention = 1 - F.adaptive_avg_pool2d(source, (args.size, args.size))
        attributed = timestamp(devices)
        write_json(directory / 'attribution.json', info)
        if info.get('valid') is False or not torch.isfinite(source).all():
            row.update(status='undefined_attribution', valid=False, attribution_seconds=attributed - prepared, total_seconds=attributed - started, failure_reason=info.get('failure_reason', 'nonfinite_attribution'))
            write_json(directory / 'metrics.json', row)
            rows.append(row)
            write_summary(root, rows)
            print(f"{directory.name}: {row['failure_reason']}; skip without evaluation", flush=True)
            continue
        from result_storage import save_masks
        save_masks(directory, masks, source)
        np.save(directory / 'control_grid.npy', (1 - retention).cpu().numpy()[0, 0])
        for name, pixels in (('insertion', x * masks + b * (1 - masks)), ('deletion', x * (1 - masks) + b * masks)):
            save_rgb(directory / f'{name}.png', pixels, processor.image_processor.image_mean, processor.image_processor.image_std)
        row.update(status='attributed', **mask_statistics(source), attribution_seconds=attributed - prepared, preparation_seconds=prepared - started, total_seconds=timestamp(devices) - started, attribution_tf_forward_calls=info['tf_forward_calls'], attribution_backward_calls=info['backward_calls'])
        write_json(directory / 'metrics.json', row)
        save_absolute(directory, space.image, source)
        if args.method == 'attnlrp':
            from code.GeoTC.attnlrp_display import save_display_view
            save_display_view(space, directory, args.exclude_first_n_tokens or 0, lambda d, m: save_absolute(d, space.image, m), 'overlay.png')
        rows.append(row)
        write_summary(root, rows)
        continue
    write_summary(root, rows)
if __name__ == '__main__':
    run(arguments())
