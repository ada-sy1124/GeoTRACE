"""Compare fixed target areas using the unchanged single-area token selector."""
from copy import copy
import csv
import json
import shutil
from pathlib import Path
from statistics import mean, median


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run_targets(args, loaded, space, reference, image_path, directory, devices, sample_index):
    from code.GeoToken_Weight.sources.v3.calibration import run_probes
    from code.GeoToken_Weight.sources.v3.token_selection import select
    directory = Path(directory)
    rows = []
    for area in args.probe_areas:
        local = copy(args)
        local.mode, local.core, local.probe_area, local.weight = 'attribute', 'geo', area, 1
        local.weight_mode = 'correlation'
        destination = directory / ('area_' + str(area))
        metrics_path = destination / 'area_metrics.json'
        if getattr(args, 'resume', False) and metrics_path.exists():
            saved = read_json(metrics_path)
            if (saved.get('requested_probes') == args.probe_count
                    and (destination / 'summary.json').is_file()
                    and (destination / 'attribution_selection.json').is_file()):
                rows.append(saved)
                print(f'{directory.parent.name}: target_area={area:g}; resume completed target', flush=True)
                continue
        if destination.exists():
            # A partial target is restarted; preserve all other completed areas.
            # In particular, do not append duplicate observations to its old log.
            shutil.rmtree(destination)
        print(f'{directory.parent.name}: target_area={area:g}; {args.probe_count} probes', flush=True)
        # Each call resets the existing per-image RNG. The same SAM permutations
        # are compared at every target, exactly as independent attribution runs.
        geographic, summary = run_probes(local, loaded, space, reference, image_path,
                                        destination, devices, sample_index)
        selection, _ = select(local, space, reference, geographic)
        # Same final weights/normalization as attribution; no optimization follows.
        write_json(destination/'attribution_selection.json', selection)
        observations = [json.loads(line) for line in
                        (destination/'observations.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        q = [r['q'] for r in observations if r['q'] is not None]
        actual = [r['actual_area'] for r in observations]
        errors = [abs(value-area) for value in actual]
        chosen = set(selection['positions'])
        correlations = [t['correlation'] for t in geographic['tokens']
                        if t['position'] in chosen and t.get('correlation') is not None]
        row = dict(target_area=area, requested_probes=args.probe_count, observations=len(observations),
            unique_masks=summary['unique_masks'], signal_coverage=len(q)/len(observations) if observations else 0.,
            coordinate_coverage=mean(r['coordinate'] is not None for r in observations) if observations else 0.,
            q_mean=mean(q) if q else None, q_median=median(q) if q else None,
            zero_q_fraction=mean(value == 0 for value in q) if q else None,
            actual_area_mean=mean(actual) if actual else None,
            actual_area_std=(sum((value-mean(actual))**2 for value in actual)/len(actual))**.5 if actual else None,
            mean_area_error=mean(errors) if errors else None, max_area_error=max(errors) if errors else None,
            q_std=summary.get('q_std'), residual_q_std=summary.get('residual_q_std'),
            residual_degrees_of_freedom=summary.get('residual_degrees_of_freedom'),
            selected_tokens=len(selection['positions']), eligible_tokens=len(selection['eligible_positions']),
            selected_fraction=len(selection['positions'])/len(selection['eligible_positions']) if selection['eligible_positions'] else None,
            selected_corr_mean=mean(correlations) if correlations else None,
            generation_calls=summary['generation_calls'], tf_forward_calls=summary['tf_forward_calls'],
            generation_seconds=summary['generation_seconds'], tf_seconds=summary['tf_seconds'],
            status=summary['status'])
        rows.append(row)
        write_json(destination/'area_metrics.json', row)
    write_json(directory/'target_areas.json', rows)
    totals = {key: sum(read_json(directory/('area_'+str(area))/'summary.json')[key]
                      for area in args.probe_areas)
              for key in ('generation_calls', 'generated_tokens', 'tf_forward_calls', 'generation_seconds', 'tf_seconds')}
    totals.update(status='area_measured', target_areas=args.probe_areas, probes_per_area=args.probe_count)
    return None, totals


def csv_file(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_targets(root, areas, selected_indices=None):
    """One row per image/target and equal-image summaries, never pooled covariance."""
    root = Path(root)
    rows = []
    for path in sorted(root.glob('*/probes/area_*/area_metrics.json')):
        sample = path.parents[2].name
        if selected_indices is not None and int(sample.split('_')[0]) not in selected_indices:
            continue
        row = read_json(path)
        if row['target_area'] in areas:
            rows.append(dict(sample=sample, **row))
    summaries = []
    metrics = ('observations', 'unique_masks', 'signal_coverage', 'coordinate_coverage',
               'q_mean', 'q_median', 'q_std', 'residual_q_std', 'zero_q_fraction',
               'actual_area_mean', 'actual_area_std', 'mean_area_error', 'max_area_error',
               'selected_tokens', 'eligible_tokens', 'selected_fraction', 'selected_corr_mean',
               'generation_calls', 'tf_forward_calls', 'generation_seconds', 'tf_seconds')
    processed = read_json(root/'samples.json') if (root/'samples.json').exists() else []
    for area in areas:
        group = [r for r in rows if r['target_area'] == area]
        summary = dict(target_area=area, processed_images=len(processed), measured_images=len(group),
                       nonempty_selection_images=sum(r['selected_tokens'] > 0 for r in group))
        for metric in metrics:
            values = [r[metric] for r in group if r.get(metric) is not None]
            summary[metric+'_mean'] = mean(values) if values else None
            summary[metric+'_median'] = median(values) if values else None
            summary[metric+'_n'] = len(values)
        summaries.append(summary)
    output = root/'area_report'
    output.mkdir(parents=True, exist_ok=True)
    csv_file(output/'comparison.csv', summaries)
    csv_file(output/'per_image.csv', rows)
    write_json(output/'summary.json', dict(target_areas=areas, processed_images=len(processed),
        invalid_reference_images=sum(r.get('status') == 'invalid_reference' for r in processed),
        comparison=summaries,
        interpretation='Every area has its own 32-or-user-specified-probe covariance and corr weights. '
                       'Summaries weight images equally. Duplicate masks reuse model calls; no automatic best-area selection.'))
    return summaries
