"""Raw iGOS+/iGOS++ on grid/SAM, native adapters and post-hoc shared evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from adapters import Teacher, image_processor_config, load
from evaluation import TokenSupport, evaluate
from raw_evaluation import PROTOCOL as RAW_PROTOCOL, control_grid, evaluate as evaluate_raw, write_summary
from geo_eval import mask_statistics, measure, reference_diagnostics, write_json, write_reference_summary
from hf_adapter import raw_functions
from prompt import GEO_PROMPT
from runpy import run_path
_prompt_config = run_path(str(Path(__file__).resolve().parents[3] / 'GeoScale/prompt.py'))
GEO_EVAL_PROMPT = _prompt_config['GEO_EVAL_PROMPT']
from GeoRound.prompt_runtime import geographic_settings, matching_reference, reference_token_limit
from records import model_devices, save_results, seed_all, timestamp
from representations import SAM
from sam_optimizer import optimize as optimize_sam
from sam_optimizer import optimize_dual as optimize_sam_dual
from selection import select, target_tokens
from update_diagnostics import UpdateRecorder

def arguments(argv=None):
    sys.path.append(str(Path(__file__).resolve().parents[3] / 'GeoRound'))
    from sample_range import add_start_option, add_random_option
    from backbone_options import EXTENDED_MODELS, add_backbone_options
    from token_prefix import add_prefix_option
    from token_weighting import parse_task_weight
    from blur_baseline import add_options as add_blur_options
    p = argparse.ArgumentParser(description=__doc__)
    add_start_option(p)
    add_random_option(p)
    p.add_argument('--normalize_token_loss', type=int, choices=(0,), default=0)
    add_blur_options(p)
    p.add_argument('--task_weight', type=float, default=100.0, help='Normalized TF multiplier: number or half the full reference token count (half); ignored when normalize_token_loss=0')
    p.add_argument('--model_path', required=True)
    p.add_argument('--model', choices=('llava_next', 'qwen3', 'qwen25', 'gemma3', *EXTENDED_MODELS), default='llava_next')
    p.add_argument('--dtype', choices=('float16', 'bfloat16', 'float32'))
    p.add_argument('--device_map', default='auto')
    p.add_argument('--attn_implementation', choices=('sdpa', 'eager', 'flash_attention_2'), default='sdpa')
    p.add_argument('--data_path', required=True)
    p.add_argument('--image_folder', required=True)
    p.add_argument('--image_key', default='image_path')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--attribution_only', action='store_true')
    p.add_argument('--prompt_file', help='Task prompt override; no change to raw selection/optimization')
    p.add_argument('--resume', action='store_true', help='Skip samples with an overlay; remove and restart the rest')
    p.add_argument('--max_samples', type=int, default=10)
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--reference_only', action='store_true')
    add_prefix_option(p, default=1)
    p.add_argument('--core', choices=('raw',), default='raw')
    p.add_argument('--method', choices=('iGOS+', 'iGOS++'), default='iGOS+')
    p.add_argument('--token_selection', choices=('source',), default='source', help='source reproduces local utils.py slicing/ID exclusions; paper uses RawGeo paper selection.')
    p.add_argument('--mask_type', choices=('grid', 'sam'), default='grid')
    p.add_argument('--sam_masks_dir')
    p.add_argument('--size', type=int, default=32)
    p.add_argument('--iterations', type=int, default=5)
    p.add_argument('--ig_iter', type=int, default=5)
    p.add_argument('--lr', type=float, default=10.0)
    p.add_argument('--momentum', type=float, default=3.0)
    p.add_argument('--L1', type=float, default=0.1)
    p.add_argument('--L2', type=float, default=1.0)
    p.add_argument('--L3', type=float, default=20.0)
    p.add_argument('--gamma', type=float, default=0.2)
    p.add_argument('--record_updates', action='store_true')
    p.add_argument('--eval_grid_size', type=int, default=32, help='Auxiliary Geo-Pred/Geo-GT grid; not raw del/ins')
    p.add_argument('--eval_steps', type=int, default=10, help='Auxiliary Geo-Pred/Geo-GT intervals; raw del/ins uses source batches')
    p.add_argument('--seed', type=int, default=42)
    add_backbone_options(p)
    args = p.parse_args(argv)
    if args.dtype is None:
        args.dtype = 'float16' if args.model == 'llava_next' else 'bfloat16'
    if args.model == 'llava_next' and args.dtype != 'float16':
        p.error('Native OneVision attribution uses float16, as in the source.')
    if args.mask_type == 'sam' and (not args.sam_masks_dir) and (not False):
        p.error('--mask_type sam requires --sam_masks_dir.')
    if min(args.size, args.iterations, args.ig_iter, args.eval_grid_size, args.eval_steps, args.max_new_tokens) < 1:
        p.error('Grid sizes, update counts, evaluation intervals and token limit must be positive.')
    return args

def run(args):
    args.max_new_tokens = reference_token_limit(args)
    from sample_range import samples
    from types import SimpleNamespace
    import transformers
    from token_prefix import prefix_metadata
    from token_weighting import task_coefficient_total, reference_token_count, token_loss_reduction
    prefix = prefix_metadata(getattr(args, 'exclude_first_n_tokens', None), args.token_selection)
    normalized = bool(getattr(args, 'normalize_token_loss', 0))
    task_weight = getattr(args, 'task_weight', 100.0)
    reduction = token_loss_reduction(args, default_normalize=0)
    task_prompt = Path(args.prompt_file).read_text(encoding='utf-8') if getattr(args, 'prompt_file', None) else GEO_PROMPT
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from resume import save_run_metadata, skip_sample
    root = Path(args.output_dir)
    if (root / 'config.json').exists() and (not args.resume):
        raise FileExistsError(f'{root} already contains an experiment; use --resume or a new directory')
    root.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    model, processor, adapter_type = load(args)
    devices = model_devices(model)
    device = model.get_input_embeddings().weight.device
    raw = raw_functions(device)
    local = Path(__file__).parent
    dual = args.method == 'iGOS++'
    optimizer_name = 'iGOS_pp' if dual else 'iGOS_p'
    optimization_calls = (4 if dual else 2) * args.iterations * args.ig_iter
    config = dict(vars(args), prompt=task_prompt, optimizer=f'copied_raw_{optimizer_name}_NAG', initialization='retention=1', selection='last_iterate', score_reduction=reduction, noise_std=0.2, spatial_regularizer='original_btv', model_input_adapter='native processors; OneVision crops grouped as one image; tuple unpack fix', **prefix, token_exclusions=raw['special_ids'] if args.token_selection == 'source' else 'model_special_ids', evaluation_protocol='token_and_reference_geo_auc_v1', coordinate_prompt=GEO_EVAL_PROMPT, coordinate_max_new_tokens=geographic_settings(args, 'evaluation')[1], geographic_reference='independent coordinate-only generation on original image', del_ins_protocol=RAW_PROTOCOL, del_ins_evaluation='original raw metric on size grid; fixed raw-selected tokens for raw and matched TF', Geo_Pred='ordinary TF exp(mean(log p)) over original non-special answer tokens', Geo_GT='coordinate-only consistency relative to coordinate-only reference; NOT ground truth', torch_version=torch.__version__, transformers_version=transformers.__version__, cuda_version=torch.version.cuda, image_processor=image_processor_config(processor.image_processor), source_hashes={str(p.relative_to(local)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [*local.glob('*.py'), local / 'llava_next/model/llava_arch.py']})
    save_run_metadata(root / 'config.json', config, args.resume)
    with Path(args.data_path).open() as handle:
        data = [json.loads(line) for line in handle if line.strip()]
    rows = []
    for index, sample in samples(data, args):
        seed_all(args.seed + index)
        start = timestamp(devices)
        path = Path(args.image_folder) / sample[args.image_key]
        directory = root / f'{index:05d}_{path.stem}'
        if skip_sample(directory, args.resume, rows):
            write_summary(root, rows)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        image = Image.open(path).convert('RGB')
        native = adapter_type(model, processor, image, task_prompt, args.max_new_tokens)
        if hasattr(native, 'image_layout'):
            write_json(directory / 'image_layout.json', native.image_layout)
            print(f'{directory.name}: image layout {native.image_layout}', flush=True)
        teacher = Teacher(native)
        x = teacher.original
        print(f'{directory.name}: reference; core={args.core} mask_type={args.mask_type}', flush=True)
        reference, _ = native.generate(x)
        reference_count = reference_token_count(reference, processor.tokenizer)
        if normalized:
            task_weight = task_coefficient_total(args, 0, default_normalize=0, reference_count=reference_count)
        reference = dict(reference, coordinate_valid=reference['valid'], valid=bool(reference['finished'] and target_tokens(reference, args.token_selection, getattr(args, 'exclude_first_n_tokens', None))))
        write_json(directory / 'reference.json', dict(reference, prompt=task_prompt, image_path=str(path)))
        row = dict(sample_id=sample.get('id', directory.name), image_path=str(path), core=args.core, method=args.method, mask_type=args.mask_type, token_selection=args.token_selection, reference_valid=reference['valid'], reference_token_count=reference_count, task_weight=args.task_weight)
        from blur_baseline import make as make_baseline
        blur_image = make_baseline(image, args, raw['get_kernel_size'])
        b = native.preprocess(blur_image)
        tokens = target_tokens(reference, args.token_selection, getattr(args, 'exclude_first_n_tokens', None))
        if tokens:
            positions, words, selection_calls = select(args, native, raw, reference, tokens, x, b)
        else:
            positions, words, selection_calls = ([], [], 0)
        write_json(directory / 'token_selection.json', dict(policy=args.token_selection, core=args.core,
            positions=positions, words=words, target_token_ids=tokens, original_token_ids=reference['token_ids'],
            selection_forward_calls=selection_calls, **prefix))
        if not positions:
            row.update(status='empty_selection', valid=False, total_seconds=timestamp(devices) - start, selection_forward_calls=selection_calls)
            write_json(directory / 'metrics.json', row)
            rows.append(row)
            write_summary(root, rows)
            continue
        regions = SAM(args.sam_masks_dir, path, image.size, device) if args.mask_type == 'sam' else None
        if regions is not None:
            write_json(directory / 'regions.json', regions.metadata())
            np.save(directory / 'region_labels.npy', regions.labels.cpu().numpy())
        prepared = timestamp(devices)
        label = torch.tensor([tokens], dtype=torch.long, device=device)
        observer = UpdateRecorder(directory) if args.record_updates and (not dual) else None
        observers = {name: UpdateRecorder(directory / f'branch_{name}') for name in ('D', 'I')} if args.record_updates and dual else None
        branches = [] if dual else None
        raw['integrated_gradient'] = native.integrated_gradient
        print(f'{directory.name}: {args.method}; {len(positions)} selected tokens; {args.iterations} fixed updates', flush=True)
        row['task_coefficient_sum'] = task_coefficient_total(args, len(positions), default_normalize=0, reference_count=reference_count)
        if regions is None:
            result = raw[optimizer_name](args, model, args.model, torch.ones(1, 1, args.size, args.size, device=device), x, b, label, size=args.size, iterations=args.iterations, ig_iter=args.ig_iter, L1=args.L1, L2=args.L2, L3=args.L3, lr=args.lr, opt='NAG', positions=positions, resolution=teacher.resolution, update_observer=observer, update_observers=observers, branch_observer=(lambda d, i: branches.extend((d, i))) if dual else None)
            masks = 1 - raw['upscale'](result[0].detach(), x, teacher.resolution)
            source_mask = F.interpolate(1 - result[0].detach(), size=(image.height, image.width), mode='bilinear', align_corners=True)
        else:
            if dual:
                result, branches = optimize_sam_dual(args, native, regions, raw, x, b, label, positions, teacher.resolution, observers)
            else:
                result = optimize_sam(args, native, regions, raw, x, b, label, positions, teacher.resolution, observer)
            masks = regions.model_mask(result[0], x, teacher.resolution)
            source_mask = regions.source_mask(result[0])
        optimized = timestamp(devices)
        row.update(status='attributed', **mask_statistics(source_mask), attribution_seconds=optimized - prepared, preparation_seconds=prepared - start, total_seconds=optimized - start, selection_forward_calls=selection_calls, optimization_forward_calls=optimization_calls, iterations=args.iterations)
        write_json(directory / 'metrics.json', dict(row, image_size=image.size, patch_shape=list(x.shape), anyres_resolution=teacher.resolution))
        save_results(directory, result, x, b, masks, source_mask, image, processor.image_processor, raw, regions, args.size, branches=branches)
        rows.append(row)
        write_summary(root, rows)
        continue
if __name__ == '__main__':
    run(arguments())
