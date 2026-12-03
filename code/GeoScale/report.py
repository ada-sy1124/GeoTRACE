"""Compare saved results on Distance's sample set; no manual sample range."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import csv
from collections import defaultdict
from statistics import mean
import math

from GeoRound.io import read, write
from GeoScale.scoring import LEGACY_TOKEN_AUC_SCORING

SCORES = ("Geo_I", "Geo_D", "Token_I", "Token_D",
          "Geo_C_I", "Geo_C_D", "mean_strength", "support_area", "high_strength_area", "attribution_seconds")
NATIVE_SCORES = ('native_I', 'native_D', 'native_gap', 'effective_area', 'effect_score',
                 'area_score', 'effect_contribution', 'area_contribution', 'effective_area_score')
RANDOM_SCORES = ('random_native_I', 'random_native_D', 'random_native_gap',
                 'random_I', 'random_D', 'random_gap', 'delta_I', 'delta_D', 'adjusted_gap',
                 'adjusted_gap_lower', 'adjusted_gap_upper', 'random_gap_mc_se')
RANDOM_COVERAGE = ('random_draws', 'valid_random_pairs', 'random_pair_coverage',
                   'complete_random_pairs', 'unique_random_masks')
SCORES += NATIVE_SCORES + RANDOM_SCORES + RANDOM_COVERAGE
FAMILIES = dict(Geo=('Geo_I', 'Geo_D'), Token=('Token_I', 'Token_D'),
                Native=('native_I', 'native_D'), Random=('adjusted_gap',))


def valid(row, keys):
    return all(row.get(k) is not None and math.isfinite(float(row[k])) for k in keys)


def family_for(metric):
    if metric in NATIVE_SCORES:
        return 'Native'
    if metric in RANDOM_SCORES or metric in RANDOM_COVERAGE:
        return 'Random'
    if metric.startswith('Token'):
        return 'Token'
    return 'Geo'


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(inputs, output):
    output = Path(output)
    experiments, distance_samples = [], {}
    for root in map(Path, inputs):
        metadata = read(root/'experiment.json') if (root/'experiment.json').exists() else {}
        files = [(path, read(path)) for path in sorted(root.glob('evaluation/*/scores.json'))]
        experiments.append((root, files))
        core = metadata.get('core') or next((row.get('core') for _, rows in files
                                            for row in rows if row.get('core')), None)
        is_distance = core in ('distance', 'geo') if core else 'distance' in root.name.lower()
        if is_distance:
            per_model = defaultdict(set)
            for _, rows in files:
                for row in rows:
                    per_model[(row['model'], row.get('mask_type'))].add(row['sample'])
            for key, ids in per_model.items():
                # With several Distance runs, the first input defines the cohort.
                distance_samples.setdefault(key, ids)
    groups = defaultdict(list)
    samples, costs = [], []
    token_versions = defaultdict(set)
    for root, files in experiments:
        for path, values in files:
            included = False
            for value in values:
                ids = distance_samples.get((value['model'], value.get('mask_type')))
                if ids is not None and value['sample'] not in ids:
                    continue
                included = True
                value = {k: v for k, v in value.items() if not k.startswith("Token_full")}
                row = dict(experiment=root.name, **value)
                row.setdefault('token_auc_scoring', LEGACY_TOKEN_AUC_SCORING)
                key = (row['model'], row.get('mask_type'), row['tau'], row['p'])
                token_versions[key].add(row['token_auc_scoring'])
                groups[(row["model"], row.get("mask_type"), row["tau"], row["p"], root.name)].append(row)
                samples.append(row)
            cost_file = path.parent / "costs.json"
            if included and cost_file.exists():
                costs.append(dict(experiment=root.name, sample=path.parent.name, **read(cost_file)))
    for key, versions in token_versions.items():
        if len(versions) > 1:
            raise ValueError(f"Token AUC scoring differs for {key}: {sorted(versions)}. "
                             "Re-evaluate the old samples with --phase evaluation --geography_only "
                             "before combining them; cached per-token probabilities are sufficient.")
    # For each metric family use the same valid image IDs across every included method.
    cohorts = defaultdict(list)
    for (model, representation, tau, power, experiment), rows in groups.items():
        cohorts[(model, representation, tau, power)].append((experiment, rows))
    common = {}
    for key, methods in cohorts.items():
        common[key] = {}
        for family, fields in FAMILIES.items():
            sets = [{r["sample"] for r in rows if valid(r, fields)}
                    for _, rows in methods]
            common[key][family] = set.intersection(*sets) if sets else set()
    summaries = []
    for (model, representation, tau, power, experiment), rows in groups.items():
        for cohort in ("available", "paired_common"):
            summary = dict(model=model, mask_type=representation, tau=tau, p=power, experiment=experiment,
                           cohort=cohort, attempted_saved_masks=len(rows),
                           token_auc_scoring=rows[0]['token_auc_scoring'])
            for family in ('Native', 'Random'):
                own = {r['sample'] for r in rows if valid(r, FAMILIES[family])}
                ids = own if cohort == 'available' else common[(model, representation, tau, power)][family]
                summary[family+'_scored_samples'] = len(ids)
                summary[family+'_coverage'] = len(ids)/len(rows) if rows else 0.
            all_areas = [r['effective_area'] for r in rows if valid(r, ('effective_area',))]
            summary['effective_area_all_masks'] = mean(all_areas) if all_areas else None
            for metric in SCORES:
                family = family_for(metric)
                candidates = rows
                if cohort == "paired_common":
                    ids = common[(model, representation, tau, power)][family]
                    candidates = [r for r in rows if r["sample"] in ids]
                if metric in NATIVE_SCORES or metric in RANDOM_SCORES:
                    candidates = [r for r in candidates if valid(r, FAMILIES[family])]
                values = [r[metric] for r in candidates if r.get(metric) is not None]
                summary[metric] = mean(values) if values else None
                summary[metric+"_n"] = len(values)
            summaries.append(summary)
    csv_file(output / "comparison.csv", summaries)
    # Shorter view of the two integrated native-mask metrics. Original AUC and
    # legacy Geo_C columns remain in comparison.csv for historical comparisons.
    native_fields = ('model', 'mask_type', 'tau', 'p', 'experiment', 'cohort',
                     'attempted_saved_masks', 'Native_scored_samples', 'Native_coverage',
                     'Random_scored_samples', 'Random_coverage', 'effective_area_all_masks',
                     *NATIVE_SCORES, *RANDOM_SCORES, *RANDOM_COVERAGE)
    csv_file(output / 'native_comparison.csv', [{k: r[k] for k in native_fields} for r in summaries])
    csv_file(output / "samples.csv", samples)
    csv_file(output / "costs.csv", costs)
    write(output / "common_samples.json", [{"model": k[0], "mask_type": k[1], "tau": k[2], "p": k[3],
          **{f: sorted(ids) for f, ids in v.items()}} for k, v in common.items()])
    print(output / "comparison.csv", flush=True)
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", default="comparison")
    a = p.parse_args()
    report(a.inputs, a.output)
