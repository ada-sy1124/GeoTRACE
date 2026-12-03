"""Post-hoc geographic scores; never used by token screening or optimization."""

SCORING_ID = "none_and_model_default_zero_v3_first_blur"
# Observed repeatedly under full-image blur. Exact four-decimal matches only.
# Counts and excluded singleton observations: default_coordinates_evidence.json.
# These are experiment scoring rules, not a detector of actual visual understanding.
DEFAULT_COORDINATES = {
    "qwen3": frozenset({(40.7128, -74.0060)}),
    "gemma3": frozenset({(34.0522, -118.2437)}),
    "llava_next": frozenset({
        (40.7128, -74.0060), (34.0740, -118.4056), (34.0756, -118.2437),
    }),
    "mistral3": frozenset({
        (40.7128, -74.0060), (35.6895, 139.7695), (37.8168, -122.4168),
        (37.7749, -122.4194), (37.7746, -122.4194),
    }),
}
DISTANCE_RADII = (1., 25., 200., 750., 2500.)
TERMINATORS = ("<end_of_turn>", "<eos>", "</s>", "<|im_end|>", "<|endoftext|>")


def zero_reason(answer, model):
    text = answer.get("text", "").strip()
    for marker in TERMINATORS:
        text = text.removesuffix(marker).rstrip()
    if answer.get("finished") and text.casefold() == "none":
        return "explicit_none"
    default = DEFAULT_COORDINATES.get(model)
    if default is not None and answer.get("valid"):
        if tuple(round(v, 4) for v in answer["coordinate"]) in default:
            return "model_default_coordinate"
    return None


def score_draw(answer, distance, reference_valid, model, mode, radii):
    """A draw's final score and its reason, separately from raw distance."""
    if not reference_valid:
        return dict(score=None, reason="invalid_reference")
    reason = zero_reason(answer, model)
    if reason is not None:
        return dict(score=0., reason=reason)
    if distance is None:
        return dict(score=None, reason=answer.get("error") or "invalid_coordinate")
    score = (sum(distance <= r for r in radii)/len(radii) if mode == "region" else
             sum(max(0., 1-distance/r) for r in DISTANCE_RADII)/len(DISTANCE_RADII))
    return dict(score=score, reason="valid_coordinate")


def score_observation(observation, model, radii):
    """Keep raw answers/distances and parsing coverage; change only score semantics."""
    answers, distances = observation["answers"], observation["distances_km"]
    draws = [score_draw(a, d, observation["reference_valid"], model, observation["mode"], radii)
             for a, d in zip(answers, distances)]
    reasons = [zero_reason(answer, model) for answer in answers]
    known = [observation["reference_valid"] and (reason is not None or distance is not None)
             for reason, distance in zip(reasons, distances)]
    count = len(answers)
    missing = count-sum(known)
    by_radius = {}
    if observation["mode"] == "region":
        for radius in radii:
            hits = sum(ok and reason is None and distance <= radius
                       for ok, reason, distance in zip(known, reasons, distances))
            by_radius[f"{radius:g}"] = dict(probability=hits/count if not missing else None,
                lower=hits/count, upper=(hits+missing)/count, hits=hits)
        q = (sum(v["probability"] for v in by_radius.values())/len(radii)
             if not missing else None)
    else:
        q = (0. if reasons[0] else sum(max(0., 1-distances[0]/r) for r in DISTANCE_RADII)/len(DISTANCE_RADII)
             ) if known[0] else None
    return dict(observation, q=q, by_radius=by_radius, valid=not missing,
        scoring=SCORING_ID, zero_score_reasons=reasons,
        draw_scores=[draw["score"] for draw in draws],
        draw_score_reasons=[draw["reason"] for draw in draws],
        zero_draws=sum(ok and reason is not None for ok, reason in zip(known, reasons)),
        scored_draws=sum(known), score_coverage=sum(known)/count)


