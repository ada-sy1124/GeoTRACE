"""One table containing every model's first-coordinate and last-coordinate results."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median

from protocol import RADII_KM, read_json, write_json, parse_output, distance_km, hits
from format_diagnostics import tables as format_tables


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, cohort):
    first = rows[0]
    n = len(rows)
    valid = [r['distance_km'] for r in rows if r['distance_km'] is not None]
    result = dict(model=first['model'], prompt_order=first['prompt_order'], cohort=cohort,
                  image_condition=first.get('image_condition', first.get('settings', {}).get('image_condition', 'original')),
                  blur_mode=first.get('settings', {}).get('blur_mode'),
                  blur_scale=first.get('settings', {}).get('blur_scale'),
                  model_path=first['model_path'], run_signature=first['run_signature'],
                  prompt_sha256=first['prompt_sha256'], max_new_tokens=first['max_new_tokens'],
                  samples=n, valid_coordinates=len(valid), invalid_coordinates=n-len(valid),
                  coordinate_coverage_pct=100*len(valid)/n,
                  finished_pct=100*sum(r['answer']['finished'] for r in rows)/n,
                  position_compliant_pct=100*sum(r['parsed']['position_compliant'] for r in rows)/n,
                  four_decimals_pct=100*sum(r['parsed']['four_decimals'] for r in rows)/n)
    for radius in RADII_KM:
        count = sum(r['hits'][str(radius)] for r in rows)
        result[f'acc_{radius}km_pct'] = 100*count/n
        result[f'hits_{radius}km'] = count
    result.update(mean_distance_valid_km=mean(valid) if valid else None,
                  median_distance_valid_km=median(valid) if valid else None,
                  total_generation_seconds=sum(r['generation_seconds'] for r in rows),
                  mean_generation_seconds=mean(r['generation_seconds'] for r in rows),
                  mean_generated_tokens=mean(len(r['answer'].get('token_ids', [])) for r in rows))
    return result


def report(inputs, output, start_sample=0, max_samples=0, prompt_order='both'):
    groups, all_rows, seen, parse_changes = defaultdict(list), [], set(), []
    for root in map(Path, inputs):
        for path in sorted(root.glob('samples/*/*.json')):
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            row = read_json(path)
            if prompt_order != 'both' and row['prompt_order'] != prompt_order:
                continue
            index = row['index']
            if index < start_sample or (max_samples and index >= start_sample+max_samples):
                continue
            # Reporting can repair parsing from stored raw answers without model
            # calls or changing any original sample files.
            parsed = parse_output(row['answer']['text'], row['prompt_order'],
                                  row['answer']['finished'], row.get('terminal_marker'))
            distance = distance_km(parsed['coordinate'], row['ground_truth']) if parsed['valid'] else None
            if parsed['coordinate'] != row['parsed']['coordinate'] or parsed['valid'] != row['parsed']['valid']:
                parse_changes.append(dict(model=row['model'], sample=row['sample'], prompt_order=row['prompt_order'],
                    source=str(path), old_coordinate=row['parsed']['coordinate'], new_coordinate=parsed['coordinate'],
                    old_valid=row['parsed']['valid'], new_valid=parsed['valid'],
                    old_distance_km=row['distance_km'], new_distance_km=distance,
                    extracted_text=parsed['coordinate_text']))
            row = dict(row, parsed=parsed, distance_km=distance, hits=hits(distance))
            groups[(row['model'], row['run_signature'], row['prompt_order'], row['prompt_sha256'])].append(row)
            all_rows.append(row)
    available = [aggregate(rows, 'all_saved') for _, rows in sorted(groups.items())]
    # Pair on the same data/image/ground truth, including failed coordinate outputs.
    by_model = defaultdict(list)
    for key, rows in groups.items():
        by_model[key[:2]].append((key[2], rows))
    paired, paired_ids = [], []
    for (model, signature), methods in sorted(by_model.items()):
        if {order for order, _ in methods} != {'first', 'last'}:
            continue
        def identity(r):
            return (r['index'], r['image_path'], tuple(r['ground_truth']))
        ids = set.intersection(*[{identity(r) for r in rows} for _, rows in methods])
        for _, rows in methods:
            selected = [r for r in rows if identity(r) in ids]
            if selected:
                paired.append(aggregate(selected, 'paired_first_last'))
        paired_ids.append(dict(model=model, run_signature=signature, indices=sorted(i[0] for i in ids)))
    out = Path(output)
    csv_file(out/'summary.csv', available)
    csv_file(out/'paired_summary.csv', paired)
    csv_file(out/'parse_changes.csv', parse_changes)
    csv_file(out/'samples.csv', [dict(model=r['model'], prompt_order=r['prompt_order'],
        image_condition=r.get('image_condition', r.get('settings', {}).get('image_condition', 'original')),
        run_signature=r['run_signature'], index=r['index'], sample=r['sample'], image_path=r['image_path'],
        true_latitude=r['ground_truth'][0], true_longitude=r['ground_truth'][1],
        predicted_latitude=r['parsed']['coordinate'][0] if r['parsed']['valid'] else None,
        predicted_longitude=r['parsed']['coordinate'][1] if r['parsed']['valid'] else None,
        distance_km=r['distance_km'], **{f'hit_{k}km':v for k,v in r['hits'].items()},
        finished=r['answer']['finished'], parse_error=r['parsed']['error'],
        position_compliant=r['parsed']['position_compliant'], four_decimals=r['parsed']['four_decimals'],
        generation_seconds=r['generation_seconds'], response=r['answer']['text']) for r in all_rows])
    formats, boundaries, frequencies = format_tables(all_rows)
    csv_file(out/'format_summary.csv', formats)
    csv_file(out/'output_boundaries.csv', boundaries)
    csv_file(out/'coordinate_frequencies.csv', frequencies)
    write_json(out/'paired_samples.json', paired_ids)
    for row in available:
        values = ', '.join(f'{r}km={row[f"acc_{r}km_pct"]:.2f}%' for r in RADII_KM)
        print(f'{row["model"]} {row["image_condition"]} {row["prompt_order"]}: n={row["samples"]}, '
              f'valid={row["valid_coordinates"]}, {values}', flush=True)
    print(out/'summary.csv', flush=True)
    return available


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--start_sample', type=int, default=0)
    parser.add_argument('--max_samples', type=int, default=0)
    parser.add_argument('--prompt_order', choices=('both', 'first', 'last'), default='both')
    args = parser.parse_args()
    report(args.inputs, args.output, args.start_sample, args.max_samples, args.prompt_order)
