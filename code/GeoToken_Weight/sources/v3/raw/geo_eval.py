"""Post-hoc records only; nothing here changes raw's optimization."""

import csv
import json
import math
import re
from pathlib import Path

from geographiclib.geodesic import Geodesic
import numpy as np
from PIL import Image


from code.GeoToken_Weight.sources.v3.raw.prompt import GEO_PROMPT


SCALES_KM = [1, 25, 200, 750, 2500]
NUMBER = r"[+-]?\d+(?:\.\d+)?"
COORDINATE = re.compile(rf"^[ \t]*({NUMBER})[ \t]*,[ \t]*({NUMBER})[ \t]*\Z", re.MULTILINE)
LABELLED_COORDINATE = re.compile(
    rf"^[ \t]*Latitude[ \t]*:[ \t]*({NUMBER})[ \t]*(?:,|\r?\n)[ \t]*"
    rf"Longitude[ \t]*:[ \t]*({NUMBER})[ \t]*\Z", re.MULTILINE | re.IGNORECASE)
FOUR_DECIMALS = re.compile(r"\s*[+-]?\d+\.\d{4}\s*,\s*[+-]?\d+\.\d{4}\s*")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def decode_answer(text, tokens, eos_ids, terminal_marker=None):
    from code.GeoRound.coordinate_output import parse_coordinate_answer
    finished = bool(tokens) and tokens[-1] in eos_ids
    return parse_coordinate_answer(dict(text=text, token_ids=tokens, finished=finished), terminal_marker)


def reference_diagnostics(answer):
    preceding_text = answer["has_preceding_text"]
    return dict(finished=answer["finished"], coordinate_valid=answer["valid"],
                coordinate_format=answer["coordinate_format"],
                coordinate_four_decimals=answer["coordinate_four_decimals"],
                four_decimal_format=answer["four_decimal_format"], has_preceding_text=preceding_text,
                layout_ok=answer["valid"] and answer["four_decimal_format"] and preceding_text,
                output_tokens=len(answer["token_ids"]))


def write_reference_summary(root, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "reference_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {key: sum(row[key] for row in rows) for key in
              ("finished", "coordinate_valid", "four_decimal_format", "has_preceding_text", "layout_ok")}
    seconds = sum(row["reference_seconds"] for row in rows)
    write_json(root / "reference_summary.json", dict(samples=len(rows), **counts,
               total_reference_seconds=seconds, mean_reference_seconds=seconds/len(rows) if rows else None))


def measure(reference, answer):
    distance = (Geodesic.WGS84.Inverse(*reference["coordinate"], *answer["coordinate"])["s12"]/1000
                if reference["valid"] and answer["valid"] else None)
    scores = [max(0., 1-distance/r) for r in SCALES_KM] if distance is not None else None
    return dict(answer, distance_km=distance, per_scale=scores,
                consistency=sum(scores)/len(scores) if scores is not None else None)


def mask_statistics(mask):
    return dict(mean_strength=float(mask.mean()), support_area=float((mask > 0).float().mean()),
                high_strength_area=float((mask > .5).float().mean()),
                intermediate_area=float(((mask > .1) & (mask < .9)).float().mean()),
                polarization=float((4*mask*(1-mask)).mean()))


def save_rgb(path, value, mean, std):
    rgb = value.detach().cpu()[0].permute(1, 2, 0).numpy()
    rgb = rgb*np.asarray(std)+np.asarray(mean)
    Image.fromarray(np.uint8(np.rint(rgb.clip(0, 1)*255))).save(path)


def write_summary(root, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    completed = [r for r in rows if r["status"] == "evaluated"]
    valid = [r for r in completed if r["valid"]]
    means = {}
    for key in ("C_I", "C_D", "distance_I_km", "distance_D_km", "mean_strength", "support_area",
                "high_strength_area", "intermediate_area", "polarization", "preparation_seconds",
                "attribution_seconds", "evaluation_seconds", "total_seconds"):
        group = valid if key in ("C_I", "C_D", "distance_I_km", "distance_D_km") else completed
        means[key] = sum(r[key] for r in group)/len(group) if group else None
    write_json(root / "summary.json", dict(samples=len(rows), completed=len(completed),
                                          valid_pairs=len(valid), means=means))
