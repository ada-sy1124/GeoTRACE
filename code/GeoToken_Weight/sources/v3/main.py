"""GeoToken hard sets with an unchanged TF inner loop and independent evaluation."""
from config import arguments

def run(args):
    import csv
    import hashlib
    import json
    from pathlib import Path
    import sys
    import time
    import shared
    from prompt_runtime import reference_token_limit, geographic_early_stop
    args.max_new_tokens = reference_token_limit(args)
    from sample_range import samples, indices
    import numpy as np
    import torch
    import transformers
    from adapters import image_processor_config, load
    from area_report import aggregate
    from area_targets import run_targets, aggregate_targets
    from calibration import run_probes
    from core import Objective
    from dual_optimizer import optimize as optimize_dual, update_metadata
    from dual_output import save_dual
    from dual_evaluation import PROTOCOL, write_summary
    from geo_eval import SCALES_KM, mask_statistics, write_json
    from output import save_absolute
    from prompts import GEO_PROMPT, probe_parser, probe_prompt, probe_token_limit
    from records import model_devices, save_results, seed_all, timestamp
    from space import prepare
    from targets import Target
    from token_prefix import prefix_metadata
    prefix = prefix_metadata(0, 'source')
    from token_selection import select
    from reuse_selection import SelectionCache, restore_selection
    from token_weighting import task_coefficient_total, token_loss_reduction
    from geography import CoordinateChannel, FORMULAS
    from update_diagnostics import UpdateRecorder
    from gradient_diagnostics import GradientRecorder
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from resume import check_probe_resume, save_run_metadata, skip_sample
    root = Path(args.output_dir)
    with Path(args.data_path).open() as handle:
        data = [json.loads(line) for line in handle if line.strip()]
    reuse = SelectionCache(args.reuse_selection_from, args) if args.reuse_selection_from else None
    if reuse:
        reuse.preflight(samples(data, args), args)
    answer_prompt = reuse.prompt if reuse else GEO_PROMPT
    screening_prompt = reuse.probe_prompt if reuse else probe_prompt(args)
    screening_parser = reuse.probe_parser if reuse else probe_parser(args)
    if (root / 'config.json').exists() and (not args.resume):
        raise FileExistsError(f'{root} already contains an experiment; use --resume or a new directory')
    root.mkdir(parents=True, exist_ok=True)
    mask_update = update_metadata(args.mask_type)
    check_probe_resume(root, args, screening_prompt, screening_parser, answer_prompt, PROTOCOL,
                       mask_update_metric=mask_update['mask_update_metric'])
    seed_all(args.seed)
    started = time.perf_counter()
    loaded = load(args)
    model, processor, _ = loaded
    devices = model_devices(model)
    loaded_at = timestamp(devices)
    sources = sorted(shared.ROOT.glob('*.py')) + sorted(shared.RAW_ROOT.rglob('*.py'))
    normalized = bool(getattr(args, 'normalize_token_loss', 1))
    task_reduction = token_loss_reduction(args)
    regularization_control = dict(mode='adaptive' if args.adaptive_regularization else 'fixed')
    if args.adaptive_regularization:
        regularization_control.update(
            coefficient_formula='rho_k(step) * norm(task_gradient) / (norm(unit_penalty_gradient_k) + 1e-12); zero when unit gradient is zero',
            target_ratios={name: getattr(args, 'reg_ratio_'+name) for name in ('L1', 'L2', 'L3')},
            L2_target_schedule='reg_ratio_L2 * exp(-gamma * zero_based_step)',
            norm_domain='Euclidean norm over both D/I retention parameter branches',
            coefficient_gradient='detached; no derivative through the coefficient',
            BTV_numerics='subtract first grid value as a constant before BTV; translation-invariant penalty',
            fixed_L1_L2_L3_used=False, task_gradient_rescaled=False,
            extra_model_calls=0)
    reuse_metadata = dict(source=str(reuse.root), prompt_policy='use saved reference prompt with saved answer IDs',
                          screening_executed=False, config_sha256=hashlib.sha256(reuse.config_path.read_bytes()).hexdigest()) if reuse else None
    save_run_metadata(root / 'config.json', dict(vars(args), project=Path(__file__).resolve().parents[2].name, prompt=answer_prompt, coordinate_early_stop=reuse.config.get('coordinate_early_stop') if reuse else geographic_early_stop(), **prefix, **mask_update, probe_prompt=screening_prompt, probe_generation_limit=reuse.config.get('probe_generation_limit') if reuse else probe_token_limit(args), probe_parser=screening_parser, selection_reuse=reuse_metadata, task=f"{('correlation' if args.weight and args.core != 'tf' else 'equal')} weights; {task_reduction}", training_geography=FORMULAS['distance'], mask_parameterization='separate D/I retention; final control product', initialization='retention=1; importance=0', selection='last_iterate', fixed_updates=True, regularizer_formula='raw L1 + BTV + decaying squared L2', regularization_control=regularization_control, evaluation_protocol=PROTOCOL, evaluation_scales_km=SCALES_KM, evaluation_used_in_optimization=False, torch_version=torch.__version__, transformers_version=transformers.__version__, cuda_version=torch.version.cuda, image_processor=image_processor_config(processor.image_processor), source_hashes={str(p.relative_to(shared.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}), args.resume)
    save_run_metadata(root / 'run_timing.json', dict(model_load_seconds=loaded_at - started, resident_models=1), args.resume)
    selected_indices = set(indices(len(data), args)) if args.random_samples or args.probe_areas else None
    rows = []

    def summarize():
        if args.mode == 'attribute':
            write_summary(root, rows)
        else:
            with (root / 'samples.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys((k for row in rows for k in row))))
                writer.writeheader()
                writer.writerows(rows)
            write_json(root / 'samples.json', rows)
            if args.probe_areas:
                aggregate_targets(root, args.probe_areas, selected_indices=selected_indices)
            else:
                aggregate(root, args.area_bin_width, selected_indices=selected_indices)
    for index, sample in samples(data, args):
        seed_all(args.seed + index)
        started = timestamp(devices)
        path = Path(args.image_folder) / sample[args.image_key]
        directory = root / f'{index:05d}_{path.stem}'
        if skip_sample(directory, args.resume, rows, mode=args.mode):
            summarize()
            continue
        directory.mkdir(parents=True, exist_ok=True)
        space = prepare(args, loaded, path, prompt=answer_prompt)
        native, x, b, regions = (space.native, space.x, space.b, space.regions)
        if hasattr(native, 'image_layout'):
            write_json(directory / 'image_layout.json', native.image_layout)
            print(f'{directory.name}: image layout {native.image_layout}', flush=True)
        print(f"{directory.name}: reference; core={args.core} method={'iGOS++'} regularizer={'raw'}", flush=True)
        cached_selection = reuse_info = None
        if reuse:
            reference, cached_selection, reuse_info = reuse.get(path, index)
            write_json(directory / 'selection_reuse.json', reuse_info)
            print(f"{directory.name}: reuse {reuse_info['source_sample']}; skip reference generation and all probes", flush=True)
        else:
            reference, _ = native.generate(x)
        reference = dict(reference, coordinate_valid=reference['valid'], valid=bool(reference['finished'] and Target.for_attribution(processor.tokenizer, reference, exclude_first_n_tokens=0).positions), validity_definition='completed nonempty RAW source attribution sequence; coordinates not required')
        if reference['valid']:
            reference['error'] = None
        write_json(directory / 'reference.json', dict(reference, prompt=answer_prompt, image_path=str(path)))
        ip = processor.image_processor
        score_weighting = True
        row = dict(sample_id=sample.get('id', directory.name), image_path=str(path), mode=args.mode, core=args.core, method='iGOS++', mask_type=args.mask_type, regularizer='raw', adaptive_regularization=bool(args.adaptive_regularization), mask_update_metric=mask_update['mask_update_metric'], weight_requested=bool(args.weight), membership_weighting=False, reference_valid=reference['valid'], reference_generation_calls=0 if reuse else 1, selection_reused=bool(reuse))
        if score_weighting:
            row.update(weight_mode='correlation', **{'correlation' + '_weighting': bool(args.weight and args.core != 'tf')})
        if not reference['valid']:
            row.update(status='invalid_reference', valid=False, total_seconds=timestamp(devices) - started)
            write_json(directory / 'metrics.json', row)
            rows.append(row)
            summarize()
            continue
        if args.mode == 'attribute' and args.exclude_coordinate_tokens:
            target = Target.for_attribution(processor.tokenizer, reference, True, exclude_first_n_tokens=0)
            write_json(directory / 'coordinate_exclusion.json', target.scope)
            row.update(exclude_coordinate_tokens=True, excluded_coordinate_tokens=len(target.scope['excluded_coordinate_positions']))
            if not target.positions:
                row.update(status='empty_token_selection', total_seconds=timestamp(devices) - started)
                write_json(directory / 'metrics.json', row)
                rows.append(row)
                summarize()
                continue
        if not reuse:
            space.geography = CoordinateChannel(args, loaded, space, directory, devices, args.seed + index, reference=dict(reference, prompt=answer_prompt))
        geographic = visual = None
        calibration = dict(generation_calls=0, generated_tokens=0, tf_forward_calls=0)
        calibrated_at = timestamp(devices)
        with torch.random.fork_rng(devices=devices):
            if reuse:
                selection = restore_selection(args, space, reference, cached_selection)
            elif args.mode == 'area' and args.probe_areas:
                geographic, calibration = run_targets(args, loaded, space, reference, path, directory / 'probes', devices, index)
            elif args.mode == 'area' or args.core == 'geo':
                geographic, calibration = run_probes(args, loaded, space, reference, path, directory / 'probes', devices, index)
            if args.mode == 'attribute' and not reuse:
                selection, visual = select(args, space, reference, geographic, visual=visual)
        calibration_seconds = timestamp(devices) - calibrated_at
        if visual is not None:
            write_json(directory / 'visual_selection.json', visual)
            calibration['tf_forward_calls'] += visual['selection_forward_calls']
        row.update(probe_signal='distance', calibration_seconds=calibration_seconds, calibration_generation_calls=calibration['generation_calls'], calibration_generated_tokens=calibration['generated_tokens'], calibration_tf_forward_calls=calibration['tf_forward_calls'], visual_selection_tf_forward_calls=visual['selection_forward_calls'] if visual else 0)
        if args.mode == 'area':
            row.update(status=calibration['status'], total_seconds=timestamp(devices) - started)
            write_json(directory / 'metrics.json', row)
            rows.append(row)
            summarize()
            continue
        selection['prompt'] = answer_prompt
        write_json(directory / 'token_selection.json', selection)
        row.update(selected_tokens=len(selection['positions']), eligible_tokens=len(selection['eligible_positions']), geographic_tokens=len(selection['geographic_positions']), visual_tokens=len(selection['visual_positions']))
        print(f"{directory.name}: selected={row['selected_tokens']}/{row['eligible_tokens']} geo={row['geographic_tokens']} visual={row['visual_tokens']}", flush=True)
        if not selection['positions']:
            row.update(status=calibration.get('status') if calibration.get('status') in ('insufficient_valid_probes', 'invalid_probe_reference') else 'empty_token_selection', total_seconds=timestamp(devices) - started)
            write_json(directory / 'metrics.json', row)
            rows.append(row)
            summarize()
            continue
        evaluation_selection = selection
        if regions is not None:
            write_json(directory / 'regions.json', dict(regions.metadata(), **mask_update,
                       gradient='ordinary_region_sum; total_gradient_divided_by_region_pixel_fraction_before_NAG'))
            np.save(directory / 'region_labels.npy', regions.labels.cpu().numpy())

        def record(name, value):
            if args.record_updates or (args.adaptive_regularization and name == 'optimization.jsonl'):
                with (directory / name).open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(value, ensure_ascii=False) + '\n')
        objective = Objective(space, reference, record, None if args.core == 'tf' else selection['positions'], weights=selection.get('weights') if args.core != 'tf' else None)
        target_metadata = dict(text=reference['text'], token_ids=objective.target.tokens, scored_positions=objective.target.positions, reduction=task_reduction, normalize_token_loss=int(normalized), task_weight=getattr(args, 'task_weight', 100.0), reference_token_count=objective.reference_token_count, task_coefficient_sum=task_coefficient_total(args, len(objective.target.positions), reference_count=objective.reference_token_count), usage=objective.target.scope['prefix_policy'] + '; equal weights on the fixed scored set', **objective.target.scope)
        if 'weights' in selection:
            target_metadata.update(weights=selection['weights'], normalized_weights=selection['normalized_weights'], reduction=task_reduction, weight_source=selection['weight_source'], usage=objective.target.scope['prefix_policy'] + '; fixed weights; ' + task_reduction)
        total = target_metadata['task_coefficient_sum']
        target_metadata['effective_coefficients'] = [total * w / sum(selection['weights']) for w in selection['weights']] if 'weights' in selection and args.core != 'tf' else [total / len(objective.target.positions)] * len(objective.target.positions)
        write_json(directory / 'tf_target.json', target_metadata)
        observer = {name: UpdateRecorder(directory / f'branch_{name}') for name in ('D', 'I')} if args.record_updates else None
        diagnostics = GradientRecorder(directory) if args.record_updates else None
        prepared = timestamp(devices)
        result, branches = optimize_dual(args, space, objective, observer, diagnostics=diagnostics)
        optimized = timestamp(devices)
        masks = 1 - space.retention_pixels(result[0].detach())
        source_mask = space.source_mask(result[0].detach())
        row.update(status='attributed', **mask_statistics(source_mask), iterations=args.iterations, optimization_seconds=optimized - prepared, attribution_seconds=calibration_seconds + optimized - prepared, optimization_tf_forward_calls=objective.tf_forward_calls, optimization_generation_calls=0, total_seconds=timestamp(devices) - started)
        write_json(directory / 'metrics.json', dict(row, image_size=space.image.size, patch_shape=list(x.shape), anyres_resolution=space.resolution))
        save_results(directory, result, x, b, masks, source_mask, space.image, ip, space.raw, regions, args.size)
        save_dual(directory, branches, result, 'adaptive raw' if args.adaptive_regularization else 'raw')
        rows.append(row)
        summarize()
        continue
if __name__ == '__main__':
    run(arguments())
