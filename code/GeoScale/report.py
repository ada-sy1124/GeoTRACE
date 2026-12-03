"""Separate components, paired common samples, coverage and computation costs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import math

from originals import read, write
from sample_range import includes, add_start_option, nonnegative
from scoring import LEGACY_TOKEN_AUC_SCORING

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


def report(inputs, output, start_sample=0, max_samples=0):
    output = Path(output)
    groups = defaultdict(list)
    samples, costs = [], []
    token_versions = defaultdict(set)
    for root in map(Path, inputs):
        if not (root / "experiment.json").exists():
            continue
        metadata = read(root / "experiment.json")
        selected_indices = set(metadata['sample_indices']) if metadata.get('random_samples', 0) else None
        for path in sorted(root.glob("evaluation/*/scores.json")):
            index = int(path.parent.name.split('_')[0])
            # Random runs summarize their recorded cohort, including indices
            # beyond max_samples; unrelated cached samples stay out.
            if (index not in selected_indices if selected_indices is not None else
                    not includes(index, start_sample, max_samples)):
                continue
            for value in read(path):
                value = {k: v for k, v in value.items() if not k.startswith("Token_full")}
                row = dict(experiment=root.name, **value)
                row.setdefault('token_auc_scoring', LEGACY_TOKEN_AUC_SCORING)
                key = (row['model'], row.get('mask_type'), row['tau'], row['p'])
                token_versions[key].add(row['token_auc_scoring'])
                groups[(row["model"], row.get("mask_type"), row["tau"], row["p"], root.name)].append(row)
                samples.append(row)
            cost_file = path.parent / "costs.json"
            if cost_file.exists():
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
    add_start_option(p)
    p.add_argument('--max_samples', type=nonnegative, default=0)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", default="comparison")
    a = p.parse_args()
    report(a.inputs, a.output, a.start_sample, a.max_samples)
