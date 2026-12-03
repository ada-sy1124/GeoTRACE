"""Execute the copied raw del/ins metric, not a reimplementation of its AUC."""

import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from code.GeoToken_Weight.sources.v3.raw.evaluation import write_summary as write_common_summary
from code.GeoToken_Weight.sources.v3.raw.geo_eval import write_json


PROTOCOL = "raw_source_del_ins_v1"


def control_grid(retention, regions, size):
    """Grid variables are used directly; SAM heatmaps use a spatial grid view."""
    if regions is None:
        return retention.detach()
    return regions.regularization_grid(retention.detach(), size)


def finite(value):
    return float(value) if math.isfinite(float(value)) else None


@torch.no_grad()
def evaluate(raw, native, args, image, baseline, retention, tokens, positions,
             directory, image_size, resolution):
    started = time.perf_counter()
    root = Path(directory)
    size = retention.shape[-1]
    count = retention.numel()
    step = max(1, count//50)
    metadata = dict(del_ins_protocol=PROTOCOL, del_ins_token_mode="raw",
        del_ins_scored_positions=list(positions), del_ins_target_token_ids=list(tokens),
        del_ins_reduction="arithmetic_mean_probability",
        del_ins_normalization="(score-baseline_score)/(original_score-baseline_score); no clipping or epsilon",
        del_ins_grid_size=size, del_ins_batch_cells=step,
        del_ins_sort="torch.argsort(retention ascending); no randomized tie order",
        del_ins_projection="raw upscale; bilinear including native anyres branches",
        del_ins_integration="literal raw metric accumulation, including final-batch conditional",
        del_ins_final_batch="source adds remaining_cell_count without multiplying by score",
        del_ins_index="literal source index; final value can exceed 1 when count % step != 0",
        del_ins_representation="native_control_grid" if args.mask_type == "grid" else "area_pooled_sam_heatmap",
        source_sha256=hashlib.sha256((Path(__file__).parent/"methods_helper.py").read_bytes()).hexdigest())
    np.save(root/"raw_eval_retention.npy", retention.cpu().numpy())
    np.save(root/"raw_eval_order.npy", torch.argsort(retention.flatten()).cpu().numpy())
    calls = 0
    records = []
    values = dict(del_auc=None, ins_auc=None, del_ins_original=None, del_ins_baseline=None,
                  del_ins_endpoint_gap=None, del_ins_positive_gap=False, del_ins_valid=False,
                  del_ins_status="empty_token_selection", del_ins_curve_points=0)
    if positions:
        label = torch.tensor([tokens], dtype=torch.long, device=image.device)
        prompt = torch.empty(1, 0, dtype=torch.long, device=image.device)

        def probabilities(a, model, ids, target, pixels, sizes):
            nonlocal calls
            calls += 1
            return native.probabilities(pixels, target[0].tolist())

        # Only native model I/O is supplied; metric, score_output and upscale
        # execute the copied source, including its precision and final batch.
        previous = raw.get("pred_probs")
        raw["pred_probs"] = probabilities
        try:
            deletion, insertion, d_curve, i_curve, index = raw["metric"](
                args, image, baseline, retention, native.model, args.model, label,
                None, None, size=size, prompt=prompt, image_size=image_size,
                positions=positions, resolution=resolution)
        finally:
            if previous is None:
                raw.pop("pred_probs", None)
            else:
                raw["pred_probs"] = previous
        original, blurred = d_curve[0][0], i_curve[0][0]
        gap = original-blurred
        defined = gap != 0 and math.isfinite(gap)
        for k, (fraction, d, i) in enumerate(zip(index, d_curve[0], i_curve[0])):
            records.append(dict(source_index=fraction, area=min(k*step, count)/count,
                selected_cells=min(k*step, count),
                D=dict(score=finite(d), normalized=finite((d-blurred)/gap) if defined else None),
                I=dict(score=finite(i), normalized=finite((i-blurred)/gap) if defined else None)))
        d, i = finite(deletion[0]), finite(insertion[0])
        valid = defined and d is not None and i is not None
        values.update(del_auc=d if valid else None, ins_auc=i if valid else None,
            del_ins_original=finite(original), del_ins_baseline=finite(blurred),
            del_ins_endpoint_gap=finite(gap), del_ins_positive_gap=gap > 0,
            del_ins_valid=valid, del_ins_status="defined" if valid else "undefined_source_normalization",
            del_ins_curve_points=len(records))
    values.update(del_ins_protocol=PROTOCOL, del_ins_token_mode="raw", del_ins_token_count=len(positions),
                  raw_evaluation_tf_forward_calls=calls, raw_evaluation_generation_calls=0,
                  raw_evaluation_seconds=time.perf_counter()-started)
    with (root/"raw_curves.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, allow_nan=False)+"\n")
    write_json(root/"raw_evaluation.json", dict(metadata, **values))
    return values


def write_summary(root, rows):
    write_common_summary(root, rows)
    root = Path(root)
    complete = [r for r in rows if r["status"] == "evaluated"]
    valid = [r for r in complete if r.get("del_ins_valid")]
    protocols = sorted({r["del_ins_protocol"] for r in complete})
    summary = json.loads((root/"summary.json").read_text())
    summary["del_ins"] = dict(completed=len(complete), valid=len(valid),
        protocol=protocols[0] if len(protocols) == 1 else None, protocols=protocols,
        token_modes=sorted({r["del_ins_token_mode"] for r in complete}),
        nonpositive_endpoint_gaps=sum(not r["del_ins_positive_gap"] for r in complete),
        means={k: sum(r[k] for r in valid)/len(valid) if valid else None for k in ("del_auc", "ins_auc")})
    write_json(root/"summary.json", summary)
    with (root/"scores.csv").open() as handle:
        reader = csv.DictReader(handle)
        fields, saved = list(reader.fieldnames), list(reader)
    extra = ("del_auc", "ins_auc", "del_ins_valid", "del_ins_status", "del_ins_token_mode", "del_ins_protocol")
    with (root/"scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields+list(extra))
        writer.writeheader()
        for previous, row in zip(saved, rows):
            writer.writerow(dict(previous, **{k: row.get(k) for k in extra}))
