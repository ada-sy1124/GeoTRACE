"""Attribution records; model-based evaluation is in GeoScale."""
import csv
from GeoToken_Weight.sources.v3.raw.geo_eval import write_json
PROTOCOL="geotoken_final_distance_v1"
FIELDS=()

def write_summary(root, rows):
    completed = [r for r in rows if r.get('status') == 'evaluated']
    keys = sorted({k for r in completed for k, v in r.items() if isinstance(v, (int, float)) or v is None})
    per_metric = {}
    for key in keys:
        values = [r[key] for r in completed if isinstance(r.get(key), (int, float)) and (not isinstance(r[key], bool))]
        if values or any((r.get(key) is None for r in completed)):
            per_metric[key] = dict(mean=sum(values) / len(values) if values else None, valid=len(values), completed=len(completed))
    paired = [r for r in completed if r['curve_valid']]
    write_json(root / 'summary.json', dict(protocol=PROTOCOL, per_metric=per_metric, selection_coverage=dict(attempted=len(rows), completed=len(completed), empty_token_selection=sum((r.get('status') == 'empty_token_selection' for r in rows)), insufficient_valid_probes=sum((r.get('status') == 'insufficient_valid_probes' for r in rows))), evaluation=dict(complete_curves=len(paired), means={key: sum((r[key] for r in paired)) / len(paired) if paired else None for key in FIELDS})))
    write_json(root / 'samples.json', rows)
    with (root / 'samples.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys((k for r in rows for k in r))))
        writer.writeheader()
        writer.writerows(rows)
    with (root / 'scores.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample_id', 'core', 'mask_type', 'status', *FIELDS, 'C_I', 'C_D', 'evaluation_coordinate_coverage'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / 'cost_summary.json', {k: v for k, v in per_metric.items() if k.endswith(('seconds', 'calls', 'generated_tokens'))})
