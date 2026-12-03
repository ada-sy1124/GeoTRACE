"""Report actual-area observations; no interpolation or automatic area selection."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def average(values):
    return float(np.mean(values)) if values else None


def aggregate(root, width, selected_indices=None):
    root = Path(root)
    image_bins, samples = [], []
    for path in sorted(root.glob("*/probes/observations.jsonl")):
        if selected_indices is not None and int(path.parent.parent.name.split('_')[0]) not in selected_indices:
            continue
        groups = {}
        observations = [json.loads(line) for line in path.read_text().splitlines()]
        summary = json.loads((path.parent/"summary.json").read_text())
        samples.append(dict(sample=path.parent.parent.name, **summary))
        for row in observations:
            area = row["actual_area"]
            # Endpoints are separate from interior bins; no exact-area claim for interiors.
            key = "original" if area == 0 else "blur" if area == 1 else f"bin_{int(area/width):03d}"
            groups.setdefault(key, {}).setdefault(row["path_id"], []).append(row)
        for key, paths in groups.items():
            all_rows = [r for rows in paths.values() for r in rows]
            path_means = [average([r["q"] for r in rows if r["q"] is not None]) for rows in paths.values()]
            valid_means = [q for q in path_means if q is not None]
            image_bins.append(dict(sample=path.parent.parent.name, bin=key,
                area=average([r["actual_area"] for r in all_rows]),
                min_area=min(r["actual_area"] for r in all_rows), max_area=max(r["actual_area"] for r in all_rows),
                q=average(valid_means), path_variance=float(np.var(valid_means)) if len(valid_means) > 1 else None,
                valid_paths=len(valid_means), observed_paths=len(paths), observations=len(all_rows),
                unique_masks=len({r["mask_key"] for r in all_rows}),
                coverage=average([float(r["valid"]) for r in all_rows]),
                blur_fraction=average([float(r["same_as_blur"]) for r in all_rows if r["same_as_blur"] is not None])))
    groups = {}
    for row in image_bins:
        groups.setdefault(row["bin"], []).append(row)
    curve = []
    for key, rows in groups.items():
        curve.append(dict(bin=key, images=len(rows),
            **{name: average([r[name] for r in rows if r[name] is not None]) for name in
               ("area", "q", "path_variance", "coverage", "blur_fraction", "unique_masks")},
            min_area=min(r["min_area"] for r in rows), max_area=max(r["max_area"] for r in rows),
            valid_images=sum(r["q"] is not None for r in rows),
            variance_images=sum(r["path_variance"] is not None for r in rows)))
    curve.sort(key=lambda r: r["area"])
    report = root/"area_report"
    report.mkdir(exist_ok=True)
    for name, rows in (("curve.csv", curve), ("per_image.csv", image_bins)):
        with (report/name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["bin"])
            writer.writeheader()
            writer.writerows(rows)
    counts = dict(images=len(samples), observations=sum(r["observations"] for r in samples),
                  generation_calls=sum(r["generation_calls"] for r in samples),
                  generation_seconds=sum(r["generation_seconds"] for r in samples))
    if (root/"samples.json").exists():
        records = json.loads((root/"samples.json").read_text())
        counts.update(processed_images=len(records), invalid_references=sum(
            r["status"] == "invalid_reference" for r in records))
    (report/"summary.json").write_text(json.dumps(dict(counts, bin_width=width, curve=curve,
        interpretation="Equal image weighting; observed actual-area bins only. Path variance is descriptive, not a confidence interval.",
        caveats="No interpolation; SAM area mismatch, prompt disagreement, duplicates and invalid coverage remain visible.",
        samples=samples), indent=2, allow_nan=False))
    if curve:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
        for axis, key, label in zip(axes, ("q", "path_variance", "coverage"),
                                    ("Continuous geographic support", "Across-path variance (within image)", "Valid coordinate fraction")):
            axis.plot([r["area"] for r in curve], [r[key] if r[key] is not None else np.nan for r in curve], "o-")
            axis.set_ylabel(label)
            axis.grid(alpha=.2)
        axes[-1].set_xlabel("Actual source-image union area")
        axes[0].set_ylim(0, 1)
        axes[-1].set_ylim(0, 1.05)
        fig.tight_layout()
        fig.savefig(report/"area_response.png", dpi=160)
        plt.close(fig)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir")
    parser.add_argument("--bin_width", type=float, default=.05)
    args = parser.parse_args()
    if not 0 < args.bin_width <= 1:
        parser.error("bin_width must be in (0,1]")
    print(aggregate(args.output_dir, args.bin_width))
