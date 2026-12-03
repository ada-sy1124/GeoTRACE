"""New geographic scale; no changes to screening, attribution or raw answers."""
import math
from GeoRound.geo_scoring import zero_reason

PROTOCOL = "geoscale_common_geo_tokens_hill_distance_v2_token_endpoint"
TOKEN_AUC_SCORING = "selected_geometric_mean_endpoint_v1"
LEGACY_TOKEN_AUC_SCORING = "selected_geometric_mean_absolute_v1"
TOKEN_SUPPORT_FORMULA = "exp(mean log p(selected tokens | full fixed original prefix, image))"


def score_observation(observation, reference, model, tau, power):
    if not reference["valid"]:
        return None, "invalid_reference"
    answer = observation["answers"][0]
    reason = zero_reason(answer, model)
    if reason:
        return 0., reason
    if not answer["valid"]:
        return None, answer.get("error") or "invalid_coordinate"
    from geographiclib.geodesic import Geodesic
    d = Geodesic.WGS84.Inverse(*reference["coordinate"], *answer["coordinate"])["s12"] / 1000
    return 1. / (1. + (d / tau) ** power), "valid_coordinate"


def selected_token_score(logp, positions, selected):
    """Equal geometric mean on one frozen set, not algorithm-specific corr weights."""
    mapping = dict(zip(positions, logp))
    chosen = [mapping[i] for i in (positions if selected is None else selected)]
    return math.exp(sum(chosen) / len(chosen)) if chosen else None


def summarize_sample(curves, native, points, reference, model, taus, power, selected, auc):
    def token(point):
        if "token_logp" not in point:
            return None
        return selected_token_score(point["token_logp"], point["token_positions"], selected)

    # At zero retained area insertion is full blur and deletion is the original.
    original, blurred = token(curves[0]['D']), token(curves[0]['I'])
    gap = (original-blurred if all(v is not None and math.isfinite(v)
                                  for v in (original, blurred)) else None)
    status = ('missing_endpoint_support' if gap is None else
              'nonpositive_endpoint_gap' if gap <= 0 else 'ok')
    rows = []
    areas = [r["area"] for r in curves]
    for tau in taus:
        row = dict(tau=tau, p=power, token_auc_scoring=TOKEN_AUC_SCORING,
                   token_original_support=original, token_blur_support=blurred,
                   token_endpoint_gap=gap, token_endpoint_status=status)
        for side in ("I", "D"):
            for name, function in (
                ("Geo", lambda x: score_observation(x["distance"], reference, model, tau, power)[0]),
                ("Token", token)):
                result = auc(areas, [function(r[side]) for r in curves])
                if name == 'Token':
                    result = dict(result)
                    if status == 'ok':
                        # Transform the raw-support integral and its missing-point
                        # bounds. Normalized support is not bounded by [0,1].
                        offset = blurred*(areas[-1]-areas[0])
                        for key in ('value', 'lower', 'upper'):
                            if result[key] is not None:
                                result[key] = (result[key]-offset)/gap
                    else:
                        result.update(value=None, lower=None, upper=None, valid_points=0)
                row[name+"_"+side] = result["value"]
                row[name+"_"+side+"_lower"] = result["lower"]
                row[name+"_"+side+"_upper"] = result["upper"]
                row[name+"_"+side+"_valid_points"] = result["valid_points"]
                # Native Token I/D remains absolute geometric support.
                row[name+"_C_"+side] = function(native[side]) if native is not None else None
        scores = [score_observation(x["distance"], reference, model, tau, power) for x in points]
        row.update(geographic_points=len(scores), geographic_scored_points=sum(s is not None for s, _ in scores),
                   geographic_valid_coordinates=sum(reason == "valid_coordinate" for _, reason in scores),
                   geographic_zero_points=sum(reason in ("explicit_none", "model_default_coordinate") for _, reason in scores),
                   selected_tokens=len(selected) if selected is not None else len(points[0].get("token_positions",[])))
        rows.append(row)
    return rows
