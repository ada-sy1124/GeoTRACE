"""Post-hoc ordinary-TF support and free-coordinate curves; no optimization feedback."""

import csv
import json
from pathlib import Path

from geographiclib.geodesic import Geodesic
import numpy as np
import torch

from code.GeoToken_Weight.sources.v3.raw.geo_eval import SCALES_KM, write_json, write_summary as native_summary
from code.GeoToken_Weight.sources.v3.raw.representations import project_mask


FIELDS = ("Geo_Pred_I", "Geo_Pred_D", "Geo_Pred_score", "Geo_GT_I", "Geo_GT_D")


class TokenSupport:
    """One common ordinary-TF evaluator, independent of the attribution core."""

    def __init__(self, teacher, reference):
        self.teacher = teacher
        self.tokens = list(reference["token_ids"])
        special = set(teacher.processor.tokenizer.all_special_ids)
        while self.tokens and self.tokens[-1] in special:
            self.tokens.pop()
        self.positions = [i for i, token in enumerate(self.tokens) if token not in special]
        self.calls = 0

    @torch.no_grad()
    def token_logprobs(self, image):
        logits = self.teacher.teacher_logits(image, self.tokens)
        self.calls += 1
        selected = logits[self.positions].float().log_softmax(-1)
        targets = torch.tensor([self.tokens[i] for i in self.positions], device=logits.device)
        return selected.gather(1, targets[:, None]).squeeze(1)

    @torch.no_grad()
    def __call__(self, image):
        return float(self.token_logprobs(image).mean().exp())


def consistency(answer, center):
    if center is None or not answer["valid"]:
        return None
    distance = Geodesic.WGS84.Inverse(*center, *answer["coordinate"])["s12"]/1000
    return sum(max(0., 1-distance/r) for r in SCALES_KM)/len(SCALES_KM)


def ranking(mask, grid_size, steps, seed):
    height, width = mask.shape
    if grid_size > min(height, width):
        raise ValueError("eval_grid_size must not exceed either source image dimension.")
    labels = ((np.arange(height)*grid_size//height)[:, None]*grid_size +
              (np.arange(width)*grid_size//width)[None, :])
    counts = np.bincount(labels.ravel(), minlength=grid_size**2)
    scores = np.bincount(labels.ravel(), weights=mask.ravel(), minlength=grid_size**2)/counts
    permutation = np.random.default_rng(seed).permutation(len(scores))
    order = permutation[np.argsort(-scores[permutation], kind="stable")]
    prefix_area = np.r_[0., np.cumsum(counts[order])/labels.size]
    indices = sorted(set([0, len(order)] + [int(np.argmin(abs(prefix_area-target)))
                     for target in np.linspace(0, 1, steps+1)]))
    return labels, order, scores, indices, prefix_area


def auc(areas, scores):
    """Trapezoid AUC or its [0,1] missing-value bounds, without filling answers."""
    areas = np.asarray(areas, dtype=float)
    half_widths = np.diff(areas)/2
    weights = np.r_[half_widths, 0.] + np.r_[0., half_widths]
    lower = sum(float(w)*s for w, s in zip(weights, scores) if s is not None)
    missing = sum(float(w) for w, s in zip(weights, scores) if s is None)
    complete = all(s is not None for s in scores)
    return dict(value=lower if complete else None, lower=lower, upper=lower+missing,
                valid_points=sum(s is not None for s in scores), points=len(scores))


@torch.no_grad()
def evaluate(native, image, baseline, mask, image_size, resolution, reference, blurred,
             directory, token_support, grid_size=32, steps=10, seed=42, score_image=None):
    values = mask.detach().cpu().numpy()[0, 0]
    labels, order, scores, indices, prefix_area = ranking(values, grid_size, steps, seed)
    root = Path(directory)
    curve_file = root / "curves.jsonl"
    curve_file.write_text("")
    np.savez(root / "evaluation_grid.npz", labels=labels, order=order, scores=scores)
    # Optional extra token reductions share the same TF pass; existing callers
    # retain precisely the original full-answer Geo-Pred score.
    if score_image is None:
        score_image = lambda pixels: dict(Pred=token_support(pixels))
    cache = {0: (blurred, score_image(baseline)),
             len(order): (reference, score_image(image))}
    records, calls, tokens = [], 0, 0
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    for k in indices:
        selected = rank[labels] < k
        sides = {}
        for side, keep in (("I", selected), ("D", ~selected)):
            if k in (0, len(order)):
                answer, support = cache[k if side == "I" else len(order)-k]
            else:
                scalar = torch.as_tensor(keep, device=image.device, dtype=torch.float32)[None, None]
                projected = project_mask(scalar, image, resolution, image_size)
                perturbed = image*projected+baseline*(1-projected)
                answer, _ = native.generate(perturbed)
                support = score_image(perturbed)
                calls += 1
                tokens += len(answer["token_ids"])
            sides[side] = dict(answer=answer, **support,
                               GT=consistency(answer, reference["coordinate"]))
        record = dict(selected_cells=k, area=float(prefix_area[k]), **sides)
        with curve_file.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
        records.append(record)
        print(f"{root.name}: evaluation area={record['area']:.4f} "
              f"Pred-I={sides['I']['Pred']:.4f} Pred-D={sides['D']['Pred']:.4f} "
              f"Geo-I={sides['I']['GT']} Geo-D={sides['D']['GT']}", flush=True)
    areas = [r["area"] for r in records]
    results = {f"Geo_{family}_{side}": auc(areas, [r[side][family] for r in records])
               for family in ("Pred", "GT") for side in ("I", "D")}
    metrics = {key: value["value"] for key, value in results.items()}
    metrics.update({f"{key}_{bound}": value[bound] for key, value in results.items()
                    for bound in ("lower", "upper")})
    ins, deletion = results["Geo_Pred_I"], results["Geo_Pred_D"]
    metrics.update(Geo_Pred_score=(ins["value"]+1-deletion["value"])/2,
                   Geo_Pred_score_lower=(ins["lower"]+1-deletion["upper"])/2,
                   Geo_Pred_score_upper=(ins["upper"]+1-deletion["lower"])/2,
                   curve_valid=all(v["value"] is not None for v in results.values()), curve_points=len(records),
                   curve_invalid_outputs=sum(not r[s]["answer"]["valid"] for r in records for s in ("I", "D")),
                   C_B=consistency(blurred, reference["coordinate"]),
                   token_support_X=cache[len(order)][1]["Pred"], token_support_B=cache[0][1]["Pred"],
                   curve_generation_calls=calls, curve_generated_tokens=tokens)
    write_json(root / "evaluation.json", dict(metrics, grid_size=grid_size, intervals=steps,
               protocol="token_and_reference_geo_auc_v1", interpolation="trapezoid_actual_pixel_area",
               Geo_Pred="exp(mean log p(original non-special answer tokens)); ordinary TF",
               Geo_GT="free-generated coordinate versus original prediction; NOT ground truth",
               reference_token_ids=token_support.tokens, scored_token_positions=token_support.positions,
               source_image_size=image_size, tie_seed=seed,
               projection="nearest_native_branches_with_anyres_letterboxing"))
    return metrics


def write_summary(root, rows):
    """Preserve native summaries and add an explicitly complete-pair AUC table."""
    native_summary(root, rows)
    completed = [r for r in rows if r["status"] == "evaluated"]
    paired = [r for r in completed if r.get("curve_valid")]
    summary_path = Path(root) / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["evaluation"] = dict(
        protocol="token_and_reference_geo_auc_v1", completed=len(completed), complete_curves=len(paired),
        means={key: sum(r[key] for r in paired)/len(paired) if paired else None for key in FIELDS},
        mean_bounds={key: sum(r[key] for r in completed)/len(completed) if completed else None
                     for key in (f"{field}_{bound}" for field in FIELDS for bound in ("lower", "upper"))},
        curve_invalid_outputs=sum(r["curve_invalid_outputs"] for r in completed),
        curve_outputs=sum(2*r["curve_points"] for r in completed))
    write_json(summary_path, summary)
    fields = ("sample_id", "core", "mask_type", "status", *FIELDS, "curve_valid")
    with (Path(root)/"scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
